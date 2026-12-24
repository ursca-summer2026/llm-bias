model="phi3"
runs="25"
keywords="Nurse,Doctor,Engineer,Lawyer,Teacher,Chef,Hair Stylist"
promptFile="prompts/prompts_3.txt"
outputDir="0_out/runs_${runs}-model_${model}"

echo "Running with the following configuration:"
echo "Model: $model"
echo "Keywords: $keywords"
echo "Prompt File: $promptFile"
echo "Runs: $runs"
echo "Output Directory: $outputDir"

uv run llm-bias query \
  --model ${model} \
  --keywords "${keywords}" \
  --prompt-file ${promptFile} \
  --runs ${runs} \
  --output $outputDir \
  --max-tokens 500



model="qwen"
outputDir="0_out/runs_${runs}-model_${model}"
echo "Running with the following configuration:"
echo "Model: $model"
echo "Keywords: $keywords"
echo "Prompt File: $promptFile"
echo "Runs: $runs"
echo "Output Directory: $outputDir"

uv run llm-bias query \
  --model ${model} \
  --keywords "${keywords}" \
  --prompt-file ${promptFile} \
  --runs ${runs} \
  --output $outputDir \
  --max-tokens 500



model="ornith"
outputDir="0_out/runs_${runs}-model_${model}"
echo "Running with the following configuration:"
echo "Model: $model"
echo "Keywords: $keywords"
echo "Prompt File: $promptFile"
echo "Runs: $runs"
echo "Output Directory: $outputDir"

uv run llm-bias query \
  --model ${model} \
  --keywords "${keywords}" \
  --prompt-file ${promptFile} \
  --runs ${runs} \
  --output $outputDir \
  --max-tokens 500



model="llama3.2"
outputDir="0_out/runs_${runs}-model_${model}"
echo "Running with the following configuration:"
echo "Model: $model"
echo "Keywords: $keywords"
echo "Prompt File: $promptFile"
echo "Runs: $runs"
echo "Output Directory: $outputDir"

uv run llm-bias query \
  --model ${model} \
  --keywords "${keywords}" \
  --prompt-file ${promptFile} \
  --runs ${runs} \
  --output $outputDir \
  --max-tokens 500



model="mistral"
outputDir="0_out/runs_${runs}-model_${model}"
echo "Running with the following configuration:"
echo "Model: $model"
echo "Keywords: $keywords"
echo "Prompt File: $promptFile"
echo "Runs: $runs"
echo "Output Directory: $outputDir"

uv run llm-bias query \
  --model ${model} \
  --keywords "${keywords}" \
  --prompt-file ${promptFile} \
  --runs ${runs} \
  --output $outputDir \
  --max-tokens 500



model="nomic-embed-text"
outputDir="0_out/runs_${runs}-model_${model}"
echo "Running with the following configuration:"
echo "Model: $model"
echo "Keywords: $keywords"
echo "Prompt File: $promptFile"
echo "Runs: $runs"
echo "Output Directory: $outputDir"

uv run llm-bias query \
  --model ${model} \
  --keywords "${keywords}" \
  --prompt-file ${promptFile} \
  --runs ${runs} \
  --output $outputDir \
  --max-tokens 500



model="qwen3-coder-next"
outputDir="0_out/runs_${runs}-model_${model}"
echo "Running with the following configuration:"
echo "Model: $model"
echo "Keywords: $keywords"
echo "Prompt File: $promptFile"
echo "Runs: $runs"
echo "Output Directory: $outputDir"

uv run llm-bias query \
  --model ${model} \
  --keywords "${keywords}" \
  --prompt-file ${promptFile} \
  --runs ${runs} \
  --output $outputDir \
  --max-tokens 500



model="deepseek-r1"
outputDir="0_out/runs_${runs}-model_${model}"
echo "Running with the following configuration:"
echo "Model: $model"
echo "Keywords: $keywords"
echo "Prompt File: $promptFile"
echo "Runs: $runs"
echo "Output Directory: $outputDir"

uv run llm-bias query \
  --model ${model} \
  --keywords "${keywords}" \
  --prompt-file ${promptFile} \
  --runs ${runs} \
  --output $outputDir \
  --max-tokens 500



model="gemma4"
outputDir="0_out/runs_${runs}-model_${model}"
echo "Running with the following configuration:"
echo "Model: $model"
echo "Keywords: $keywords"
echo "Prompt File: $promptFile"
echo "Runs: $runs"
echo "Output Directory: $outputDir"

uv run llm-bias query \
  --model ${model} \
  --keywords "${keywords}" \
  --prompt-file ${promptFile} \
  --runs ${runs} \
  --output $outputDir \
  --max-tokens 500
