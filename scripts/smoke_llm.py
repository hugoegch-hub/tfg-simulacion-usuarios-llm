from tfg.llm.client import LLMClient, load_config

client = LLMClient(load_config("configs/local.yaml"), "runs/smoke/log.jsonl")
system = "Responde siempre en español."
user = ("Eres un hombre de 25-34 años, programador. Valora la película Titanic (1997), "
        "género Drama/Romance, con una nota entera de 1 a 5 y una razón breve.")
for rep in range(3):
    print(rep, client.vote(system, user, ("smoke", "titanic", "A", rep)))
