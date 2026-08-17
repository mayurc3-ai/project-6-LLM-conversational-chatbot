"""
This script implements a simple chatbot using a sequence-to-sequence model from the 
Hugging Face Transformers library. The chatbot uses the "facebook/blenderbot-400M-distill" model 
to generate responses based on user input and conversation history.The chatbot maintains a 
conversation history, processes user input, generates responses, and displays them in the console.
 The conversation continues until the user types 'exit'.
"""

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

model_name = "facebook/blenderbot-400M-distill"

# Load model (download on first run and reference local installation for subsequent runs)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
tokenizer = AutoTokenizer.from_pretrained(model_name)
conversation_history = []
print("Chatbot ready! (type 'exit' to quit)\n")

while True:
    # keep only recent conversation (prevents confusion)
    conversation_history = conversation_history[-6:]

    # Encoding the conversation history
    history_string = "\n".join(conversation_history)

    # Fetch prompt from user
    input_text = input("> ")
    ## This will help you exit by typing exit in the prompt 
    if input_text.lower() == "exit":
        break
    
    # Tokenization of user prompt and chat history
    prompt = history_string + f"\nUser: {input_text}\nBot:"

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512
        )
    
    # Generate response from the model
    outputs = model.generate(
        **inputs,
        max_new_tokens=60,
        no_repeat_ngram_size=3,
        repetition_penalty=1.3,
        do_sample=True,
        temperature=0.6,
        top_p=0.85
        )
    
    # Decode output
    response = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
    print("Bot:", response)

    # Update conversation history
    conversation_history.append(f"User: {input_text}")
    conversation_history.append(f"Bot: {response}")
