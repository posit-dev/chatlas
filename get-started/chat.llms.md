# Hello chat

Once you’ve choosen a [model](../get-started/models.llms.md), initialize the relevant [`Chat`](../reference/Chat.llms.md) client instance. Here you access to handful of parameters, most importantly the `model` and `system_prompt`:

``` python
import chatlas as ctl

chat = ctl.ChatOpenAI(
    model="gpt-5.4",
    system_prompt="You are a helpful assistant.",
)
```

Soon we’ll learn more about the [system prompt](../get-started/system-prompt.llms.md), but for now, just know that it is the primary place for you (the developer) to influence the model’s behavior.

## Submit input

Use the [`.chat()` method](../reference/Chat.llms.md#chat) to submit input and get a streaming response echoed back to an interactive display, like a notebook or console. This echoing behavior is great for interactive prototyping, but not for other settings, such as web apps or GUIs. In the latter case, use the [`.stream()` method](../get-started/stream.llms.md) instead to get a response generator that you can consume and display however you like.

## Notebook

Video of streaming chat in a *notebook*

## Console

Video of streaming chat in a *console*

> **TIP:**
>
> Apply `str()` to the return value of `.chat()` to get the model’s response as a string. If you find yourself doing this, however, consider using `.stream()` instead. This is because `.chat()` will wait/block until the model has finished generating its response, which can take a while for large models.
>
> ``` python
> response = chat.chat("What's my name?")
> str(response)
> ```

> **TIP:**
>
> Control what content gets echoed through the `echo` parameter. By default, the model’s text response, as well as tool calls and their results, are echoed. This is convenient for verifying what information was passed to the model, but can be a bit verbose. Instead, you may want to restrict what is echoed to just the model’s text response.
>
> ``` python
> # Echo only the model's text response
> chat.chat("What's my name?", echo="text")
> ```

## Multi-modal input

The `.chat()` method also accepts input other than text, such as images, PDFs, plain-text/data files, and more. These content objects can be created using a function such as [`content_image_url()`](../reference/content_image_url.llms.md), [`content_pdf_file()`](../reference/content_pdf_file.llms.md), [`content_document_file()`](../reference/content_document_file.llms.md), etc.

``` python
import chatlas as ctl
chat = ctl.ChatOpenAI()
chat.chat(
  ctl.content_image_url("https://www.python.org/static/img/python-logo.png"),
  "Can you explain this logo?"
)
```

    The Python logo features two intertwined snakes in yellow and blue,
    representing the Python programming language. The design symbolizes...

Use [`content_document_file()`](../reference/content_document_file.llms.md) for plain text, Markdown, CSV, code, and other non-PDF documents, instead of reading the file yourself and pasting its contents into a prompt string. The model sees it as an attached document rather than as prose, and `ChatOpenAI()` can additionally parse office formats like `.docx`/`.xlsx`:

``` python
# WARNING: don't actually ask an LLM to perform data analysis for you,
# unless it is equipped with a code execution tool.
chat.chat(
  ctl.content_document_file("quarterly-report.csv"),
  "Summarize the trends in this data.",
)
```

> **WARNING:**
>
> Not every model supports every content type. Please refer to the documentation for the specific model you’re using to see which content types are supported.

For a large file, or one you want to reference across many turns, upload it once with [`chat.files.upload()`](../reference/FileManager.llms.md#upload) instead of re-sending its bytes every time:

``` python
uploaded = chat.files.upload("quarterly-report.pdf")
chat.chat(uploaded, "Summarize the key findings.")
chat.chat(uploaded, "Now list the risks mentioned.")
```

Uploading has two catches. It only works with `ChatOpenAI()`, `ChatAnthropic()`, and `ChatGoogle()`, and what you get back is an id rather than the file itself, so a chat containing one won’t replay against a different provider. Gemini also deletes uploaded files after 48 hours. When in doubt, stick with `content_*_file()`.

See [`chat.files`](../reference/FileManager.llms.md) for the full set of upload/list/download/delete operations and provider support notes, and [`ContentUploaded`](../reference/types.ContentUploaded.llms.md) for the reference type it returns.

## Chat history

Note that `chat` is a stateful object, and accumulates conversation history by default. This is the behavior you typically want to multi-turn conversations since it allows the model to remember previous interactions.

``` python
import chatlas as ctl
chat = ctl.ChatOpenAI()
chat.chat("My name is Chatlas.")
chat.chat("What's my name?")
```

    Your name is Chatlas.

This means that the model is provided the entire conversation history on each new submission. This again is typically the desirable behavior, but sometimes you may want to fork, reset, condense, or otherwise [manage history](#manage-history).

## Dedicated chat

When you’re first starting out testing the capabilities of a model, repeatedly calling `.chat()` is a bit tedious. Instead, consider using the [`.console()`](../reference/Chat.llms.md#console) or [`.app()`](../reference/Chat.llms.md#app) methods to launch a dedicated chat interface. They will save you a bit of typing and, in the case of `.app()`, enables a more interactive, browser-based, experience.

> **NOTE:**
>
> Remember that `chat` is a stateful object, so the history is retained across calls to `.console()` and `.app()`.

## Web app

[![Screenshot of a dedicated chat web app](../images/chat-app.png)](../images/chat-app.png "Screenshot of a dedicated chat web app")

Screenshot of a dedicated chat web app

## Console

[![Screenshot of a dedicated chat console](../images/chat-console.png)](../images/chat-console.png "Screenshot of a dedicated chat console")

Screenshot of a dedicated chat console

## Save history

Printing `chat` at the console shows the conversation history, but you can also `.export()` it to a more readable markdown or HTML file. When exporting to HTML, you’ll get a display similar to the [dedicated chat app](#dedicated-chat).

``` python
chat.export("chat.html")
```

> **TIP:**
>
> Since [`Turn`](../reference/Turn.llms.md)s inherit from pydantic’s [`BaseModel`](https://docs.pydantic.dev/latest/usage/models/#model), you can also serialize/unserialize them to JSON, which is useful for saving/loading the history to/from a database or file.
>
> ``` python
> turns = chat.get_turns()
> turns_json = [x.model_dump_json() for x in turns]
> turns_restored = [Turn.model_validate_json(x) for x in turns_json]
> ```

## Manage history

The `chat` history is stored as a list of [`Turn`](../reference/Turn.llms.md) objects. To get/set them, use `.get_turns()` / `.set_turns()`.

### Reset

Here’s an example of how to reset the history:

``` python
chat.set_turns([])
chat.chat("What's my name?")
```

    I don’t know your name unless you choose to share it with me. 

### Fork

You can also fork the history by copying the `chat` object. This is useful if you want to create a new conversation with a different context, but still want to keep the original conversation history intact.

``` python
import copy

chat_fork = copy.deepcopy(chat)
chat_fork.chat("My name is Chatlas.")
chat_fork.chat("What's my name?")
```

    Your name is Chatlas.

``` python
chat.chat("What's my name?")
```

    I don’t know your name unless you choose to share it with me.

### Condense

You can also condense the history asking the LLM to summarize it. This is useful if you want to keep the context of the conversation, but don’t want to provide the entire history to the model on each new submission.

``` python
chat.chat("My name is Chatlas.")
chat.chat("Can you summarize our conversation so far?")
chat.set_turns([chat.get_last_turn()])
```

To condense automatically as the conversation grows, even partway through a [tool-calling](../get-started/tools.llms.md) loop, register an [`.on_request_start()`](https://posit-dev.github.io/chatlas/reference/Chat.html#chatlas.Chat.on_request_start) callback. It runs before each request to the model, so it can shrink the history with `.set_turns()` before it’s sent. This one summarizes the conversation once the last request used 80% of the model’s context window:

``` python
from chatlas import AssistantTurn, ChatAnthropic, UserTurn

chat = ChatAnthropic()
limit = chat.get_max_context_length()

def condense(turns):
    history = chat.get_turns()
    last = history[-1] if history else None
    if not isinstance(last, AssistantTurn) or not last.tokens:
        return
    if sum(last.tokens) < 0.8 * limit:
        return

    transcript = "\n\n".join(f"{t.role}: {t.text}" for t in history[:-1])
    summary = ChatAnthropic().chat(
        "Summarize this conversation, keeping any details needed to continue it:\n\n"
        + transcript,
        echo="none",
    )
    chat.set_turns([UserTurn(f"Summary of our conversation so far:\n\n{summary}"), last])

chat.on_request_start(condense)
```

The most recent assistant turn is kept as-is because, partway through a tool-calling loop, it holds the tool requests whose results are about to be sent.
