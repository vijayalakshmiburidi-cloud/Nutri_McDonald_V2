# main_UI.py
import os
import uuid
import gradio as gr
from pyngrok import ngrok
from datetime import datetime
import random 



import re

def normalize_chat_text(text):
    text = (text or "").lower().strip()

    # Reduce 3+ repeated letters to 2:
    # "hiiii" -> "hii", "helloooo" -> "helloo"
    text = re.sub(r"(.)\1{2,}", r"\1", text)
    
    # Normalize punctuation and whitespace
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def is_greeting(text):
    normalized = normalize_chat_text(text)

    return normalized in {
        "hi", "hello", "hey", "hiya",
        "hi there", "hello there", "hey there",
        "how are you", "how are u", "how r u",
        "hello how are you", "hi how are you",
        "hey how are you",
        "good morning", "good afternoon", "good evening",
    }


def is_farewell_or_thanks(text):
    normalized = normalize_chat_text(text)

    return normalized in {
        "bye", "k bye", "ok bye", "okay bye",
        "goodbye", "bye bye", "see you", "see you later",
        "thanks", "thank", "thank you", "thank u",
        "thx", "thank you so much", "thanks a lot",
    }


# Import the main agent orchestrator function from our core package
from core.orchestratorllm import agent


def chat(message, history, incoming_state, request: gr.Request):
    """
    Cleans incoming user text inputs and routes them along with the 
    isolated user session ID, aligning all return values to prevent Gradio unpack crashes.
    """
    clean_message = message.strip()
    session_state = incoming_state

    # 📁 1. If this is a fresh connection, generate the date-device tracking ID string first
    
    if not session_state:
            current_date = datetime.now().strftime("%Y-%m-%d") # Format: 2026-10-09
            
            user_agent = request.headers.get("user-agent", "UnknownDevice")
            device_id = "DesktopBrowser"
            if "iphone" in user_agent.lower():
                device_id = "iPhone"
            elif "android" in user_agent.lower():
                device_id = "Android"
            elif "ipad" in user_agent.lower():
                device_id = "iPad"
                
            current_time = datetime.now().strftime("%H-%M-%S") # Format: 14-35-22
    
             # 🎲 FIX: Generate a random 4-digit unique token number to ensure no file name collides
            unique_token = f"{random.randint(1000, 9999)}" # Format example: 4852
            
            # Combine them into a clean, human-readable date-wise path token string
            session_state = f"{current_date}_{device_id}_{current_time}_{unique_token}"


    # 🛑 SHORT-CIRCUIT 1: Prevent blank inputs
    if not clean_message:
        response = "Please ask a question about the McDonald's India menu!"
        new_history = history + [{"role": "user", "content": message}, {"role": "assistant", "content": response}]
        return gr.update(value=""), new_history, session_state

    # 2. Standalone farewell or thanks
    if is_farewell_or_thanks(clean_message):
        response = (
            "Thank you for visiting McDonald's India! "
            "Have a wonderful day ahead! 🍔"
        )
        new_history = history + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": response},
        ]
        return gr.update(value=""), new_history, session_state

    
    # 3. Standalone greeting
    if is_greeting(clean_message):
        response = (
            "Hello! I am your McDonald's India AI Assistant. "
            "How can I help you explore our menu metrics today?"
        )
        new_history = history + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": response},
        ]
        return gr.update(value=""), new_history, session_state


    # 3. Pass clean_message as the 1st argument and session_id as the 2nd argument
    response = agent(clean_message, session_state)
     # 📁 FIX: Convert the user and assistant data into explicit modern Gradio message dicts
    new_user_msg = {"role": "user", "content": message}
    new_assistant_msg = {"role": "assistant", "content": response}
    updated_history = history + [new_user_msg, new_assistant_msg]
    
    # Return cleanly to update the UI without throwing format exceptions!
    return gr.update(value=""), updated_history, session_state

# We use gr.Blocks to cleanly introduce isolated user session tracking variables
with gr.Blocks() as demo:
    # Generates a unique string hash token per fresh browser tab instance
    session_state = gr.State(None)
    chatbot = gr.Chatbot(label="🍔 McDonald's India AI Assistant")
    msg = gr.Textbox(placeholder="Ask me about McDonald's nutritional information...")
    examples = gr.Examples(
        examples=[
            "Which burger has lowest calories?",
            "Tell me about McVeggie Burger",
            "Healthy breakfast options under 200 calories?",
            "How many items are in McCafe?"
        ],
        inputs=msg,
    )
    # Simple and robust chat handler connection block
    msg.submit(
        fn=chat, 
        inputs=[msg, chatbot, session_state], 
        outputs=[msg, chatbot, session_state]
    )

# 1. Force kill any old dangling ngrok proxy processes running in the background
ngrok.kill()

# 2. Authenticate using the token stored securely in your .env file
NGROK_TOKEN = os.environ.get("NGROK_AUTH_TOKEN")
if not NGROK_TOKEN:
    print("⚠️ Warning: NGROK_AUTH_TOKEN not found in .env file!")
else:
    ngrok.set_auth_token(NGROK_TOKEN)

# 3. Configure designated interface networking port
TARGET_PORT = 7860 

# 4. Open the secure public HTTPS tunnel link mapping (bind_tls=True enforces HTTPS)
public_url = ngrok.connect(TARGET_PORT, bind_tls=True)
print(f"\n🚀 SECURE PUBLIC TUNNEL ACTIVE! Share this link with your friends:\n👉 {public_url.public_url}\n")

# 5. Launch the local Gradio server locked onto the target port configuration
demo.launch(share=False, server_port=TARGET_PORT)
