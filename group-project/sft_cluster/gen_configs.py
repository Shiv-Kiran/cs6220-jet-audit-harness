# Arm configs for audit-JET SFT round 1 on Qwen3-30B-A3B, safe modes only (megatrain-next status 2026-10-09):
#   adam: overlapped CPU Adam in the backward, FP32 split masters, interval 1 (paper 30-B8 / L-bwd-adam-c1)
#   muon: legacy bwd-muon CPU update, muon_cpu_pipeline off, interval 4 (paper 30-N3); both unclipped.
# Avoided: the bwd-muon CPU-momentum pipeline (cold-cache deadlock, fix unvalidated), fwd-adam, legacy fwd-muon GPU update.
# Batch 144 = production; 24,329 samples -> 169 steps per epoch, 507 steps = 3 epochs.
# Round 2 (configs-main/, megatrain-next main 316b4dd): adam unchanged; muon = paper 30-svc-N7 (C++ Muon service,
# interval 1, alias layers), same muon_lr grid.
MODEL = ('{name: "/mnt/shared/yuxuan/models/Qwen3-30B-A3B", dtype: "bfloat16", master_dtype: "float32", '
         'attn_implementation: "flash_attention_2", experts_implementation: "megatrain_triton", trust_remote_code: true}')
DATA = '{name: "audit_jet_train_A_full", dataset_dir: "/mnt/shared/yuxuan/audit-sft-20261008/data", max_seq_len: 1024}'
STEPS = 507
ADAM = ('{type: "deepspeed_adam", adam_schedule: "overlapped", embed_head_adam: "cpu", overlap_boundary: true, '
        'gradient_transport: "nccl", beta1: 0.9, beta2: 0.999, eps: 1.0e-08}')
MUON = ('{type: "muon", muon_ownership: "matrix", gradient_transport: "nccl", muon_schedule: "last_microbatch", '
        'muon_update_device: "cpu", overlap_boundary: true, embed_head_adam: "gpu", muon_ns_kernel: "triton", '
        'muon_cpu_pipeline: "off", muon_lr: %s, beta1: 0.9, beta2: 0.999, eps: 1.0e-08}')
MEM_ADAM = ('{num_grad_slabs: 12, checkpoint_interval: 1, weight_transport: "sharded", numa_placement: true, '
            'layer_buffers: 5, alias_layers: true}')
MEM_MUON = '{num_grad_slabs: 12, checkpoint_interval: 4, weight_transport: "sharded", numa_placement: true}'
MUON_SVC = MUON.replace('muon_cpu_pipeline: "off"', 'muon_cpu_pipeline: "service"')


def write(name, comment, lr, opt, mem, out="configs"):
    with open(f"{out}/{name}.yaml", "w") as f:
        f.write(f"# {comment}\nmodel: {MODEL}\ndataset: {DATA}\n")
        f.write(f"training: {{batch_size: 144, gradient_accumulation_steps: 1, num_steps: {STEPS}, learning_rate: {lr}, "
                f"weight_decay: 0.01, seed: 42, max_grad_norm: .inf}}\n")
        f.write(f"optimizer: {opt}\nmemory: {mem}\nlogging: {{log_interval: 1, enable_timing: true}}\n")


for lr in ("1.0e-05", "2.0e-05", "5.0e-05"):
    write(f"adam-lr{lr}", f"audit SFT bwd-adam (30-B8), lr {lr}, {STEPS} steps", lr, ADAM, MEM_ADAM)
for mlr in ("2.0e-04", "4.0e-04", "1.0e-03"):
    write(f"muon-mlr{mlr}", f"audit SFT legacy bwd-muon (30-N3, CPU pipeline off), muon_lr {mlr}, embed/head Adam 2e-5, "
          f"{STEPS} steps", "2.0e-05", MUON % mlr, MEM_MUON)

for lr in ("1.0e-05", "2.0e-05", "5.0e-05"):
    write(f"adam-lr{lr}", f"audit SFT round 2 bwd-adam (30-B8), lr {lr}, {STEPS} steps", lr, ADAM, MEM_ADAM, "configs-main")
for mlr in ("2.0e-04", "4.0e-04", "1.0e-03"):
    write(f"muon-mlr{mlr}", f"audit SFT round 2 bwd-muon with the C++ Muon service (30-svc-N7), muon_lr {mlr}, "
          f"embed/head Adam 2e-5, {STEPS} steps", "2.0e-05", MUON_SVC % mlr, MEM_ADAM, "configs-main")

# Leave-one-user-out (configs-louo/, data-louo-<U>/ from agent/split_louo.py): the test user never appears in training.
# Fixed a priori, not selected on B: Adam lr 2e-5 (production default), Muon muon_lr 4e-4 (clip study); the final
# step (3 epochs) is the reported checkpoint.
LOUO_STEPS = {"Fred": 456, "Max": 447, "David": 426}
for u, n in LOUO_STEPS.items():
    data = DATA.replace("audit_jet_train_A_full", f"audit_jet_louo_{u}").replace("/data\"", f"/data-louo-{u}\"")
    for name, comment, lr, opt in ((f"adam-louo-{u}", "bwd-adam (30-B8), lr 2e-5", "2.0e-05", ADAM),
                                   (f"muon-louo-{u}", "bwd-muon service (30-svc-N7), muon_lr 4e-4", "2.0e-05", MUON_SVC % "4.0e-04")):
        with open(f"configs-louo/{name}.yaml", "w") as f:
            f.write(f"# audit SFT leave-one-user-out ({u} held out), {comment}, {n} steps = 3 epochs\n"
                    f"model: {MODEL}\ndataset: {data}\n")
            f.write(f"training: {{batch_size: 144, gradient_accumulation_steps: 1, num_steps: {n}, learning_rate: {lr}, "
                    f"weight_decay: 0.01, seed: 42, max_grad_norm: .inf}}\n")
            f.write(f"optimizer: {opt}\nmemory: {MEM_ADAM}\nlogging: {{log_interval: 1, enable_timing: true}}\n")

# Distillation (configs-distill/, data-distill/ from agent/build_distill.py): Qwen learns gpt-6.1-sol's verdicts on
# label-agnostic ledger A cases with the v2s prompt. Fixed a priori: bwd-adam lr 2e-5, 3 epochs, final checkpoint.
import os
if os.path.exists("../sft_distill/train.jsonl"):
    n = sum(1 for _ in open("../sft_distill/train.jsonl"))
    steps = 3 * -(-n // 144)
    data = DATA.replace("audit_jet_train_A_full", "audit_jet_distill_gpt").replace("/data\"", "/data-distill\"")
    os.makedirs("configs-distill", exist_ok=True)
    with open("configs-distill/adam-distill-gpt.yaml", "w") as f:
        f.write(f"# audit SFT distilled from gpt-6.1-sol verdicts ({n} ledger A cases), bwd-adam (30-B8), lr 2e-5, "
                f"{steps} steps = 3 epochs\nmodel: {MODEL}\ndataset: {data}\n")
        f.write(f"training: {{batch_size: 144, gradient_accumulation_steps: 1, num_steps: {steps}, learning_rate: 2.0e-05, "
                f"weight_decay: 0.01, seed: 42, max_grad_norm: .inf}}\n")
        f.write(f"optimizer: {ADAM}\nmemory: {MEM_ADAM}\nlogging: {{log_interval: 1, enable_timing: true}}\n")
