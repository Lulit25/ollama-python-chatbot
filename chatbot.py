from openai import OpenAI
from dotenv import load_dotenv
import os
import json 
import uuid
import logging
from datetime import datetime


load_dotenv()


def setup_logger():
    """
    Sets up the logger for the application.
    """
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.DEBUG)
    
    # Create a file handler to log messages to a file
    log_file = "app.log"
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.DEBUG)
    
    # Create a console handler to log messages to the console
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    
    # Create a formatter and set it for both handlers
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    # Add the handlers to the logger
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger

def intialize_client(useOllama: bool = True):
    """
    Initializes the OpenAI client using the API key from environment variables.
    """
    
    if(useOllama):
        client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
    else:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable is not set.")
        client = OpenAI(api_key=api_key)
    return client




class chatbot:
    def __init__(self, useOllama: bool = True):
        self.client = intialize_client(useOllama)
        self.logger = setup_logger()
        self.logger.info("Chatbot initialized successfully.")
        self.useOllama = useOllama
        self.model = "llama3.2" if useOllama else "gpt-4o"
        self.session_id = str(uuid.uuid4())
        self.messagges = [{
            "role":"system", "content": "you are a helpful assistant that provides information and answers questions to the best of your ability."
        }]
        
        
    def chat(self, prompt: str):
        """
        Sends a prompt to the OpenAI API and returns the response.
        """
        
        log_entry ={
            "timestamp": datetime.now().isoformat(),
            "level": "INFO",
            "prompt": prompt,
            "type": "user_input",
            "model": self.model,
            "metadata": {
                "session_id": self.session_id,
                "useOllama": self.useOllama
            }
        }
        
        self.logger.info(json.dumps(log_entry))
        self.messagges.append({"role":"user", "content": prompt})
        
        startTime = datetime.now()
        try:
            self.logger.info(f"Sending prompt {prompt}")
            response = self.client.chat.completions.create(
                model=self.model,
                messages=self.messagges
            )
            endTime = datetime.now()
            duration = (endTime - startTime).total_seconds()
            self.logger.info(f"Chat completion took {duration} seconds.")
            assistant_response = response.choices[0].message.content
            
            log_entry ={
                "timestamp": datetime.now().isoformat(),
                "level": "INFO",
                "response": assistant_response,
                "type": "model_response",
                "model": self.model,
                "metadata": {
                    "session_id": self.session_id,
                    "model": self.model,
                    "duration_seconds": duration,
                    "tokens_used": response.usage.total_tokens if hasattr(response, 'usage') and hasattr(response.usage, 'total_tokens') else None
                }
            }
            self.logger.info(json.dumps(log_entry))     
            self.messagges.append({"role":"assistant", "content": assistant_response})
            return assistant_response
        except Exception as e:
            self.logger.error(f"Error during chat completion: {e}")
            return None
        
def main():
    bot = chatbot(useOllama=True)
    print("Welcome to the Chatbot! Type 'exit' or 'quit' to end the conversation.")
    print("using Ollama" if True else "using OpenAI") 
    print("session ID:", bot.session_id)
    
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ["exit", "quit"]:
            print("Exiting the chatbot. Goodbye!")
            break
        response = bot.chat(user_input)
        if response:
            print(f"Bot: {response}\n")
        else:
            print("Bot: Sorry, I couldn't process your request.")   
            
if __name__=="__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nChatbot interrupted by user.")
    except Exception as e:
        print(f"An error occurred: {e}")