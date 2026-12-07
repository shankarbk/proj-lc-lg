from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()  # Loads GOOGLE_API_KEY from your .env file


def main():
    print("Hello from hello-world!")
    information = """Vinayak Damodar Savarkar[a] (Marathi: विनायक दामोदर सावरकर; 28 May 1883 – 26 February 1966) was an Indian politician and ideologue. 
    He developed the Hindu nationalist political ideology of Hindutva in his 1923 pamphlet entitled Essentials of Hindutva, published while he was incarcerated at Ratnagiri.
    Savarkar began his political activities as a high school student and continued at Fergusson College in Pune.[1] He and his brother founded a secret society called Abhinav Bharat Society. 
    When Savarkar travelled to England for his law studies, he involved himself with organisations such as India House and the Free India Society. 
    He also published books advocating complete Indian independence by revolutionary means."""

    summary_template = """
    Given the information {information}, about the person, I want to create:
    1. Short summary
    2. Two interesting facts
    """

    summary_prompt_template = PromptTemplate(
        input_variables=["information"],
        template=summary_template,
    )

    # Initialize the Gemini chat model
    llm = ChatGoogleGenerativeAI(temperature=0, model="gemini-3.8-flash")

    # The pipe sybol here is called LCEL - LangChain Expression Language 
    # LCEL syntax creates a unified, reusable chain that handles data flow between components automatically. 
    # This makes the code more maintainable, allows for easy composition of complex pipelines, provides built-in error handling, and enables advanced   features like streaming and parallel execution. 
    # You can reuse the chain multiple times with different inputs without manually managing the data flow between prompt and LLM.
    chain = summary_prompt_template | llm

    response = chain.invoke(input={"information": information})
    print(response.content)


if __name__ == "__main__":
    main()
