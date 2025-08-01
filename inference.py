#Copy each block into your own google colab notebook to run



###Block-1
%%capture
!pip install unsloth
# Also get the latest nightly Unsloth!
!pip uninstall unsloth -y && pip install --upgrade --no-cache-dir --no-deps git+https://github.com/unslothai/unsloth.git
###Block-1



###Block-2
import asyncio
import json
from unsloth import FastLanguageModel

modelPath_0 = "your_own_model_file_path"
modelPath_1 = "your_own_model_file_path"
modelPath_3 = "your_own_model_file_path"
promptPath = "your_own_prompt_file_path.jsonl"
answerPath_0_0 = "your_own_answer_file_path"
answerPath_0_1 = "your_own_answer_file_path"
answerPath_1_0 = "your_own_answer_file_path"
answerPath_1_1 = "your_own_answer_file_path"
answerPath_3_0 = "your_own_answer_file_path"
answerPath_3_1 = "your_own_answer_file_path"
answers = ""
prompts = []
currentPromptIndex = 0
###Block-2



###Block-3
max_seq_length = 2048 # Choose any! We auto support RoPE Scaling internally!
dtype = None # None for auto detection. Float16 for Tesla T4, V100, Bfloat16 for Ampere+
load_in_4bit = True # Use 4bit quantization to reduce memory usage. Can be False.

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = modelPath_3, # YOUR MODEL YOU USED FOR TRAINING
    max_seq_length = max_seq_length,
    dtype = dtype,
    load_in_4bit = load_in_4bit,
)

FastLanguageModel.for_inference(model) # Enable native 2x faster inference
###Block-3



###Block-4
def loadPrompts():
    f = open(promptPath, "r")
    rawData = list(f)

    for data in rawData:
        content = json.loads(data)
        prompts.append(content['text'])

loadPrompts()
###Block-4



###Block-5
print(prompts)
print(len(prompts))
###Block-5



###Block-6
async def generateOutput(prompt):
    global answers

    input = tokenizer([prompt], return_tensors = "pt").to("cuda")
    output = model.generate(**input, max_new_tokens = 512, use_cache = True, temperature = 1.5, min_p = 0.1)
    answers = tokenizer.batch_decode(output)[0]
###Block-6



###Block-7
async def recursivePrint():
    global currentPromptIndex
    global answers

    if currentPromptIndex == 0:
        await generateOutput(prompts[currentPromptIndex])

    if "assistant" in answers and answers.count("<|eot_id|>") > 1:
        print(currentPromptIndex)
        jsonObject = { "text": answers }
        f = open(answerPath_3_1, "a")
        f.write(json.dumps(jsonObject) + "\n")
        f.close()
        currentPromptIndex += 1
        answers = ""

        if currentPromptIndex < len(prompts):
            await generateOutput(prompts[currentPromptIndex])
            await recursivePrint()

    else:
        await asyncio.sleep(2)
        await recursivePrint()

await recursivePrint()
###Block-7