export HF_HOME=${P11_ROOT:-.}/hf PYTHONPATH=${P11_ROOT:-.}/pylib
for m in FacebookAI/roberta-base microsoft/deberta-v3-base Qwen/Qwen2.5-7B-Instruct; do
  nice -n 19 python -c "from huggingface_hub import snapshot_download as s; print(s(\"$m\", allow_patterns=[\"*.json\",\"*.safetensors\",\"*.txt\",\"*.model\",\"merges.txt\",\"vocab*\"]))"
done
