#!/bin/bash
# Download extra generators/classifier for the ACL experiments (no GPU use).
cd ${P11_ROOT:-.}
export PYTHONPATH=${P11_ROOT:-.}/pylib HF_HOME=${P11_ROOT:-.}/hf
for m in microsoft/deberta-v3-base allenai/OLMo-2-1124-7B-Instruct ibm-granite/granite-3.3-8b-instruct; do
  python -c "from huggingface_hub import snapshot_download as s; print(s(\"$m\", allow_patterns=[\"*.json\",\"*.safetensors\",\"*.model\",\"*.txt\",\"*.py\",\"tokenizer*\",\"*.tiktoken\"]))" && echo "OK $m" || echo "FAIL $m"
done
echo DL_ALL_DONE
