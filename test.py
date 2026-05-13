from gradio_client import Client

client = Client("skwembeproff/testfalcon")

result = client.predict(
    prompt="Both lungs are clear and expanded. Heart and mediastinum normal.",
    api_name="/generate"
)

print(result)