import os
from agents import Agent,Runner,AsyncOpenAI,OpenAIChatCompletionsModel
from agents.run import RunConfig
from dotenv import load_dotenv

load_dotenv()
gemini_api_key = os.getenv("GEMINI_API_KEY")

if not gemini_api_key:
   raise ValueError("API_KEY Environment variable is not set.")

external_api_key = AsyncOpenAI(
   api_key=gemini_api_key,
   base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)

model = OpenAIChatCompletionsModel(
   model="gemini-2.0-flash",
   openai_client=external_api_key
)


config = RunConfig(
   model=model,
   tracing_disabled=True,
)

def main():
   print("Wellcome to the Math tutor!")
   print("")
   print("You can ask me any math question, and I will try to help you.")
   print("")
   print("For example, you can ask me to solve equations, explain concepts, or help with homework.")
   print("")
   print("Type 'exit' to quit the program.")
   print("")
   user_question = input("What is your math question? ")

   agent = Agent(
      name="Math Tutor",
      instructions="A helpful math tutor that can answer math questions from basic classes to university level.",
      model=model,
   )

   result = Runner.run_sync(agent, user_question, run_config=config)
   print("Answer:", result)

if __name__ == "__main__":
   main()
   print("Exiting the Math tutor. Goodbye!")
