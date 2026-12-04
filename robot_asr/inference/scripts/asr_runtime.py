"""Shared inference loader: preserve the full base model, offload when VRAM is scarce."""
import os
from pathlib import Path
import torch
from qwen_asr import Qwen3ASRModel
from qwen_asr.core.transformers_backend import Qwen3ASRForConditionalGeneration
from accelerate import dispatch_model, infer_auto_device_map

def cpu_audio_inputs(module,args,kwargs):
    def move(x):
        if torch.is_tensor(x):return x.to(device='cpu',dtype=torch.float32 if x.is_floating_point() else x.dtype)
        return x
    return tuple(move(x) for x in args),{k:move(v) for k,v in kwargs.items()}

def load_asr(model_path):
    torch.set_num_threads(int(os.getenv('ASR_CPU_THREADS','6')))
    if os.getenv('ASR_RUNTIME_MODE') == 'single_cuda_bf16':
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError('The selected runtime requires a CUDA GPU with BF16 support')
        model = Qwen3ASRModel.from_pretrained(str(model_path), dtype=torch.bfloat16,
            device_map='cuda:0', attn_implementation='sdpa',
            max_inference_batch_size=1, max_new_tokens=512)
        model.runtime = 'single_cuda_bf16'
        return model
    budgets={}
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            free,_=torch.cuda.mem_get_info(i)
            # Leave room for activations and fluctuating allocations in other jobs.
            budget=int(free/1024**2)-1024
            if budget>=512:budgets[i]=f'{budget}MiB'
    budgets['cpu']='16GiB'
    kwargs={'dtype':torch.float16 if len(budgets)>1 else torch.float32,
            'attn_implementation':'sdpa','max_inference_batch_size':1,'max_new_tokens':512}
    kwargs['device_map']='cpu'
    # Its convolution outputs are added to positional buffers inside forward;
    # splitting that audio encoder across devices breaks those additions.
    Qwen3ASRForConditionalGeneration._no_split_modules=[
        'Qwen3ASRAudioEncoder','Qwen3ASRThinkerTextDecoderLayer']
    print('Loading ASR with VRAM budgets:',budgets,flush=True)
    model=Qwen3ASRModel.from_pretrained(str(model_path),**kwargs)
    model.runtime='cpu_fp32'
    if len(budgets)>1:
        # The audio encoder needs substantial convolution workspace. Keep it on
        # CPU in float32 and distribute only the text decoder across the GPUs.
        # Detach it during dispatch so Accelerate cannot offload it back to CUDA.
        encoder=model.model.thinker.audio_tower
        encoder.float()
        encoder.register_forward_pre_hook(cpu_audio_inputs,with_kwargs=True)
        model.model.thinker.audio_tower=torch.nn.Identity()
        mapping=infer_auto_device_map(model.model,max_memory=budgets,dtype=torch.float16,
            no_split_module_classes=['Qwen3ASRThinkerTextDecoderLayer'])
        model.model=dispatch_model(model.model,device_map=mapping,
            offload_dir=str(Path(model_path).parent/'inference_offload'))
        model.model.thinker.audio_tower=encoder
        model.device=torch.device('cuda:'+str(min(k for k in budgets if isinstance(k,int))))
        model.dtype=torch.float16
        model.runtime='audio_cpu_fp32_text_fp16'
        model.model.hf_device_map['thinker.audio_tower']='cpu-float32'
    print('Device map:',getattr(model.model,'hf_device_map',{}),flush=True)
    return model
