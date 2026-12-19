# Structured data

LLMs are quite good at finding structure in unstructured input like text, images, etc. Though not always perfect, this can be a very helpful way to reduce the amount of manual work needed to extract information from a large amount of text or documents. Here are just a few scenarios where this can be useful:

1.  [**Article summaries**](../structured-data/article-summary.llms.md): Extract key points from lengthy reports or articles to create concise summaries for decision-makers.
2.  [**Entity recognition**](../structured-data/entity-recognition.llms.md): Identify and extract entities such as names, dates, and locations from unstructured text to create structured datasets.
3.  [**Sentiment analysis**](../structured-data/sentiment-analysis.llms.md): Extract sentiment scores and associated entities from customer reviews or social media posts to gain insights into public opinion.
4.  [**Classification**](../structured-data/classification.llms.md): Classify text into predefined categories, such as spam detection or topic classification.
5.  [**Image/PDF input**](../structured-data/multi-modal.llms.md): Extract data from images or PDFs, such as tables or forms, to automate data entry processes.

## Basic usage

To extract data, provide some input and a [pydantic model](https://docs.pydantic.dev/latest/concepts/models/) to [the `.chat_structured()` method](../reference/Chat.llms.md#chat_structured). The pydantic `BaseModel` defines the data structure to extract from the input. It should include the field names and types that you want to extract, and the LLM will do its best to fill in the values for those fields. Here’s a simple example text extraction:

``` python
import chatlas as ctl
from pydantic import BaseModel

class Person(BaseModel):
    name: str
    age: int

chat = ctl.ChatOpenAI()
chat.chat_structured(
  "My name is Susan and I'm 13 years old", 
  data_model=Person,
)
```

``` python
name='Susan' age=13
```

Note that input can be any type of content, including text, images, and pdfs:

``` python
from chatlas import content_image_url

class Image(BaseModel):
    primary_shape: str
    primary_colour: str

chat.chat_structured(
  content_image_url("https://www.r-project.org/Rlogo.png"),
  data_model=Image,
)
```

``` python
primary_shape='rectangle' primary_colour='blue'
```

## Using tools

If the chat has [tools](../get-started/tools.llms.md) registered, the model can call them before it returns the data. This is useful when some of the data isn’t in the input and has to be looked up:

``` python
def get_current_temperature(city: str) -> float:
    """Get the current temperature (in Celsius) for a city."""
    return 21.0

class CityWeather(BaseModel):
    city: str
    temperature_celsius: float

chat = ctl.ChatOpenAI()
chat.register_tool(get_current_temperature)
chat.chat_structured("What's the weather like in Paris?", data_model=CityWeather)
```

``` python
city='Paris' temperature_celsius=21.0
```

Some providers don’t accept tools and structured output in the same request. If yours rejects the request, pass `include_tools=False` to leave the tools out of that call (they stay registered on the chat):

``` python
chat.chat_structured("Paris is 21 degrees today.", data_model=CityWeather, include_tools=False)
```

Not every structured output mode can call tools. When chatlas extracts the data with a forced tool call (`structured_output_mode="tool"`, older Claude models, and Bedrock models without native structured output), the tools are sent, but the model has to answer with the data straight away.

## Add descriptions

In addition to the model definition with field names and types, you may also want to provide the LLM with an additional context about what each field/model represents. In this case, include a `Field(description="...")` for each field, and a docstring for each model. This is a good place to ask nicely for other attributes you’ll like the value to have (e.g. minimum or maximum values, date formats, …). There’s no guarantee that these requests will be honoured, but the LLM will usually make a best effort to do so.

``` python
class Person(BaseModel):
    """A person"""

    name: str = Field(description="Name")

    age: int = Field(description="Age, in years")

    hobbies: list[str] = Field(
        description="List of hobbies. Should be exclusive and brief."
    )
```

## Advanced data types

This section covers some of the more advanced data types you may encounter when using `.chat_structured()`, like data frames, required vs optional fields, and unknown keys.

> **TIP:**
>
> Before proceeding, consider exploring some of the examples in the structured data section, such as [article summaries](../structured-data/article-summary.llms.md).

### Data frames

If you want to define a data frame like `data_model`, you might be tempted to create a model like this, where each field is a list of scalar values:

``` python
class Persons(BaseModel):
    name: list[str]
    age: list[int]
```

This however, is not quite right because there’s no way to specify that each field should have the same length. Instead you need to turn the data structure “inside out”, and instead create an array of objects:

``` python
class Person(BaseModel):
    name: str
    age: int

class Persons(BaseModel):
    persons: list[Person]
```

If you’re familiar with the terms between row-oriented and column-oriented data frames, this is the same idea.

### Required vs optional

By default, model fields are in a sense “required”, unless `None` is allowed in their type definition. Including `None` is a good idea if there’s any possibility of the input not containing the required fields as LLMs may hallucinate data in order to fulfill your spec.

For example, here the LLM hallucinates a date even though there isn’t one in the text:

``` python
class ArticleSpec(BaseModel):
    """Information about an article written in markdown"""

    title: str = Field(description="Article title")
    author: str = Field(description="Name of the author")
    date: str = Field(description="Date written in YYYY-MM-DD format.")

prompt = """
Extract data from the following text:

<text>
# Structured Data
By Carson Sievert

When using an LLM to extract data from text or images, you can ask the chatbot to nicely format it, in JSON or any other format that you like.
</text>
"""

chat = ChatOpenAI()
chat.chat_structured(prompt, data_model=ArticleSpec)
```

``` python
title='Structured Data' author='Carson Sievert' date='2023-10-01'
```

Note that I’ve used more of an explict prompt here. For this example, I found that this generated better results and that it’s a useful place to put additional instructions.

If I let the LLM know that the fields are all optional, it’ll return `None` for the missing fields:

``` python
class ArticleSpec(BaseModel):
    """Information about an article written in markdown"""

    title: str = Field(description="Article title")
    author: str = Field(description="Name of the author")
    date: str | None = Field(description="Date written in YYYY-MM-DD format.")

chat.chat_structured(prompt, data_model=ArticleSpec)
```

``` python
title='Structured Data' author='Carson Sievert' date=None
```

### Unknown keys

``` python
from chatlas import ChatAnthropic


class Characteristics(BaseModel, extra="allow"):
    """All characteristics"""

    pass


prompt = """
Given a description of a character, your task is to extract all the characteristics of that character.

<description>
The man is tall, with a beard and a scar on his left cheek. He has a deep voice and wears a black leather jacket.
</description>
"""

chat = ChatAnthropic()
chat.chat_structured(prompt, data_model=Characteristics)
```

``` python
height='tall' facial_hair='beard' scars='scar on left cheek' voice='deep voice' clothing='black leather jacket' gender='man'
```

> **WARNING:**
>
> This example only works with Claude, not GPT or Gemini, because only Claude supports adding arbitrary additional properties.
>
> That said, you could prompt an LLM to suggest a `BaseModel` for you from the unstructured input, and then use that to extract the data. This is a bit more work, but it can be done.

## Streaming structured data

To see structured data as it’s generated, pass `data_model` to [`.stream()`](../reference/Chat.llms.md#stream) (or `.stream_async()`). Each chunk is a fragment of JSON, so join the chunks and parse once at the end:

``` python
import chatlas as ctl
from pydantic import BaseModel

class Person(BaseModel):
    name: str
    age: int

chat = ctl.ChatOpenAI()
chunks = list(chat.stream("John, age 15, won first prize", data_model=Person))
person = Person.model_validate_json("".join(chunks))
```

Some models can’t stream structured data, for example when chatlas extracts it with a tool call because the model doesn’t support native structured output for that schema. In that case, chatlas warns and yields the complete JSON as a single chunk, so the same code still works.

## Native output or a tool call

With Claude models, and with `ChatBedrock()`, chatlas can extract the data in two ways: the model’s native structured output, or a tool call that takes the data as its arguments. By default it uses native output, which streams, and falls back to the tool call when the model or the schema isn’t supported (e.g., Claude’s native output rejects a recursive model).

You rarely need to choose, but you can by setting `structured_output_mode` on the [`Model`](../reference/types.Model.llms.md):

``` python
import chatlas as ctl
from chatlas.types import Model

chat = ctl.ChatBedrock(
    model=Model(name="us.anthropic.claude-sonnet-5-5", structured_output_mode="tool")
)
```

`"native"` uses only native output, so an unsupported model or schema is an error; `"tool"` uses only the tool call.
