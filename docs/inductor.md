# TorchInductor integration for BERT inference

Replace one trained query projection before compiling a Hugging Face BERT model. The example assumes a BERT-base model already on the target H100 in FP16.

```python
import torch
from dietcode.cost_model import DietCodePredictor
from dietcode.inductor import DietCodeLinear

bert.eval()
attn = bert.encoder.layer[0].attention.self
model = DietCodePredictor.load("configs/models/h100-bert-seed0.json")
attn.query = DietCodeLinear(attn.query, model).eval()
compiled = torch.compile(bert, backend="inductor", fullgraph=True)
```

Run under `torch.inference_mode()`. For a variable sequence length greater than one, mark dimension 1 of the input tensors with `torch._dynamo.mark_dynamic(input_tensor, 1)` before calling the compiled model. The module snapshots the linear weight in the row-major layout the kernels require. The compiled graph calls `dietcode::mm`; its fake implementation supplies the output shape and its runtime implementation picks a kernel from the frozen shortlist. CPU and non-FP16 projections use PyTorch linear.

## H100 result

We replaced the 768 → 768 query projection in **one BERT-base encoder layer** (batch 16, fixed random weights, FP16, scaled dot-product attention). The H100 seed-0 shortlist is from the [128-length experiment](figures/h100-joint-tuning/). The query projection has a different output width from the 2304-wide projection in that experiment.

Both compiled layers passed the FP32 reference check at 1, 2, 7, 15, 31, 48, 65, 96 and 127 tokens. Forcing every dimension dynamic produced NaNs even in the baseline on PyTorch 2.5.1. With only sequence length marked dynamic, each captured two graphs, one for the singleton length and one for longer inputs. Each DietCode graph contained one custom matrix multiplication. We recorded its selected configuration at the Triton launch and observed the GPU kernel in the CUDA profiler at every length. The query used three distinct configurations.

**The DietCode layer took 54.5% longer than standard TorchInductor** (geometric mean of paired per-length medians). Timings cover warm whole-layer execution, including Python dispatch and GPU work. Weight packing, compilation and profiler collection ran outside the timer. This measures a single inference layer with synthetic inputs. [Samples and selected kernels](figures/h100-inductor/bert-layer.json)

With the project and GPU dependencies installed, reproduce with:

```bash
.venv-gpu/bin/python -m pip install 'transformers==4.46.3'
.venv-gpu/bin/python scripts/validate_inductor_bert.py --output results/bert-layer.json
```
