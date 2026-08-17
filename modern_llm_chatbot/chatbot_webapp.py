from flask import Flask, request, render_template
from flask_cors import CORS
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import warnings

app = Flask(__name__)
CORS(app)

# Suppress unnecessary Hugging Face warning messages
warnings.filterwarnings("ignore")


# ---------------------------------------------------------
# Model configuration
# ---------------------------------------------------------

model_name = "HuggingFaceTB/SmolLM2-360M-Instruct"

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.unk_token

# Load model
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map="cpu",
    torch_dtype=torch.float32
)


# ---------------------------------------------------------
# Chatbot class
# ---------------------------------------------------------

class Chatbot:
    """Manages conversation history and generates responses."""

    def __init__(self):
        self.messages = [
            {
                "role": "system",
                "content": (
                    "You are a helpful AI assistant. "
                    "Remember information provided by the user during the conversation. "
                    "Give short and concise answers in 2-3 lines."
                )
            }
        ]

    def generate_response(self, input_text):
        """Generate a response while maintaining conversation history."""

        # Add user message
        self.messages.append({
            "role": "user",
            "content": input_text
        })

        # Keep only the system message and recent conversation
        self.messages = (
            [self.messages[0]] + self.messages[1:][-10:]
        )

        # Apply chat template
        tokenized = tokenizer.apply_chat_template(
            self.messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
            max_length=512
        )
        
        # Generate response
        with torch.inference_mode():
            outputs = model.generate(
                tokenized["input_ids"],
                attention_mask=tokenized["attention_mask"],
                max_new_tokens=60,
                temperature=0.5,
                top_p=0.8,
                do_sample=True,
                repetition_penalty=1.3,
                no_repeat_ngram_size=3,
                pad_token_id=tokenizer.pad_token_id
            )

        # Decode generated tokens
        response = tokenizer.decode(
            outputs[0][tokenized["input_ids"].shape[-1]:],
            skip_special_tokens=True
        )

        # Add assistant response to conversation history
        self.messages.append({
            "role": "assistant",
            "content": response
        })

        return response


# Create chatbot instance
chatbot = Chatbot()


# ---------------------------------------------------------
# Flask routes
# ---------------------------------------------------------

@app.route('/', methods=['GET'])
def home():
    return render_template('index.html')


@app.route("/chatbot", methods=["POST"])
def handle_prompt():
    """Handle chatbot API requests."""

    data = request.get_json()
    input_text = data["content"]

    response = chatbot.generate_response(input_text)

    return response


# ---------------------------------------------------------
# Run Flask application
# ---------------------------------------------------------

if __name__ == "__main__":
    app.run()
