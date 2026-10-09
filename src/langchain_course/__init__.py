from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langfuse.langchain import CallbackHandler

load_dotenv()

langfuse_handler = CallbackHandler()

def main() -> None:
    print("Hello from langchain-course!")
    information = """Elena Andreyevna Rybakina[a] (born 17 June 1999) is a Russian-born Kazakhstani professional tennis player. She is currently ranked world No. 1 in singles by the Women's Tennis Association (WTA). Rybakina has won 14 WTA Tour–level singles titles, including three majors, two WTA 1000 titles, and the 2025 WTA Finals. She is the first Kazakhstani player to win a major, and to be ranked in the world's top 10.
A former junior world No. 3, Rybakina initially represented Russia before switching federations to Kazakhstan in 2018. She had a breakout year in 2020 when she played in five finals, the most of any player that year, and reached her first major quarterfinal in both singles and doubles at the 2021 French Open. Rybakina won her first major title at the 2022 Wimbledon Championships and finished runner-up at the 2023 Australian Open, which saw her debut in the top 10 in the singles rankings. In 2025, she won the WTA Finals, followed by Australian Open and US Open titles in 2026, which saw her achieve the No. 1 ranking for the first time.
Rybakina is noted for her excellent serve and ability to generate high-powered groundstrokes, and plays primarily from the baseline. She is known for her calm demeanour on court, and is sometimes referred to by the nickname "Ice Queen".
"""
    summary_template = """
    given the information {information} about a person I want you to create:
    1. A short summary
    2. two interesting facts about them
    """

    summary_prompt_template = PromptTemplate(
        input_variables=["information"], template=summary_template
    )
    llm = ChatOpenAI(temperature=0, model="gpt-5")
    chain = summary_prompt_template | llm

    response = chain.invoke(input={"information": information}, config={"callbacks": [langfuse_handler]})
    print(response.content)

if __name__ == "__main__":
    main()
