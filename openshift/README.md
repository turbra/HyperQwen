# Deploy HyperQwen on OpenShift AI

Choose the guide for the model you want to serve on a single unshared 24 GB RTX 3090.

| Model | Context window | Speculative decoding | Deployment guide |
|---|---:|---|---|
| Qwen4-35B-A3B | 49,152 tokens | Native multi-token prediction (MTP) | [Deploy Qwen4-35B-A3B](qwen4-35b-a3b/README.md) |
| Qwen3.8-27B | 32,768 tokens | DFlash2 drafter | [Deploy Qwen3.8-27B](qwen3.8-27b/README.md) |

Each guide includes the model’s runtime, storage requirements, client access and validation steps.
