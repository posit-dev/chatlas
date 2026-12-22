# MCP tools

[Model Context Protocol (MCP)](https://modelcontextprotocol.io) is a standard way to give LLMs access to [tools](../get-started/tools.llms.md) that run in another program or on another machine. There are [many MCP servers available](https://glama.ai/mcp/servers), and chatlas can use the tools from any of them.

For example, [MCP Console](https://github.com/posit-dev/mcp-console) gives an LLM a live R, Python, and SQL session to work in. Add it to a [Shiny](https://shiny.posit.co/py/) chatbot, and you have a data analyst that runs real code, shows its plots in the conversation, and remembers its work from one question to the next:

[![A chatbot's reply to 'Now fit a line for each species. What changes?', showing a scatterplot with three upward trend lines and an explanation of Simpson's paradox.](../images/mcp-console-shiny.png)](../images/mcp-console-shiny.png "Asked to fit a line for each species, the LLM picks up the data it already loaded and finds that the overall trend reverses.")

Asked to fit a line for each species, the LLM picks up the data it already loaded and finds that the overall trend reverses.

This article covers the basics of registering MCP tools, then [builds that app](#mcp-console).

> **NOTE:**
>
> To use MCP tools, install the `mcp` extra:
>
> ``` bash
> pip install 'chatlas[mcp]'
> ```

## Registering tools

Use [`.register_mcp_tools()`](../reference/Chat.llms.md#chatlas.Chat.register_mcp_tools) to give a chat the tools from an MCP server. You can point it at a server in three ways.

### Run a command

Many servers run locally, as a program that chatlas starts for you (known as the stdio transport). Provide the `command` and its `args`:

``` python
from chatlas import ChatOpenAI

with ChatOpenAI() as chat:
    chat.register_mcp_tools(command="uvx", args=["mcp-server-fetch"])
    chat.chat("Summarize the content at https://www.python.org")
```

The `with` block [stops the server](#closing) when you’re done.

The server doesn’t see your environment variables, so if it needs one (e.g., an API key), pass it with `env`.

### Connect to a URL

If a server is already running, whether on your machine or a remote one, connect to its `url`:

``` python
chat.register_mcp_tools(url="http://localhost:8000/mcp")
```

If it requires authentication, pass `headers` (e.g., `{"Authorization": f"Bearer {token}"}`). For OAuth or a proxy, see [`http_client`](../reference/Chat.llms.md#chatlas.Chat.register_mcp_tools).

### Use a config file

Many servers document their setup as JSON, in the format used by Claude, Cursor, and other apps:

``` json
{
  "mcpServers": {
    "fetch": {
      "command": "uvx",
      "args": ["mcp-server-fetch"]
    },
    "github": {
      "url": "https://api.githubcopilot.com/mcp/",
      "headers": {"Authorization": "Bearer ${GITHUB_TOKEN}"}
    }
  }
}
```

Save it to a file, and register every server in it at once:

``` python
chat.register_mcp_tools(config="mcp.json")
```

`${GITHUB_TOKEN}` is filled in from your environment variables, which keeps secrets out of the file. To use only some of the servers, name them with `servers`.

> **WARNING:**
>
> A config file can run any command on your machine, so only use one you trust.

### Choose which tools to use

Some servers come with more tools than you need. Pick the ones you want with `include_tools` (or drop some with `exclude_tools`), and use `namespace` to avoid name clashes with your other tools:

``` python
chat.register_mcp_tools(
    config="mcp.json",
    servers="github",
    include_tools=["search_issues"],
    namespace="github",
)
```

These work with `command` and `url` too. With `config`, they apply to one server at a time.

### Clean up

A server that chatlas starts keeps running, along with any state it holds, until you close the chat. A `with` block does that for you. Otherwise (e.g., in a notebook), call `chat.close()` when you’re done.

To remove a server but keep chatting, give it a `name` and unregister it:

``` python
chat.register_mcp_tools(command="uvx", args=["mcp-server-fetch"], name="fetch")
chat.unregister_mcp_tools("fetch")
```

### Async

In async code, such as a Shiny app, use the `_async` version of each method:

``` python
async with ChatOpenAI() as chat:
    await chat.register_mcp_tools_async(command="uvx", args=["mcp-server-fetch"])
    await chat.chat_async("Summarize the content at https://www.python.org")
```

Without `async with`, call `await chat.close_async()` when you’re done.

## A data analysis app with MCP Console

LLMs are good at writing code, but not at computing precise results in their heads. MCP Console lets them do what an analyst would: load some data, look at it, and follow up on what they find.

### What it does

This app answers questions about the [Palmer Penguins](https://allisonhorst.github.io/palmerpenguins/) data:

[![The app's start page: a greeting and three suggested questions, titled Find a trend, Compare groups, and Build a model.](../images/mcp-console-greeting.png)](../images/mcp-console-greeting.png)

Click the first suggestion, and the LLM writes some Python, runs it, and explains the plot:

[![A scatterplot of bill depth against bill length with a downward trend line. The reply notes the points form clusters, which are probably species.](../images/mcp-console-trend.png)](../images/mcp-console-trend.png)

It noticed the clusters, so ask it to fit a line for each species. That leads to the plot at the top of this article, where the trend reverses. The LLM didn’t need to load the data again, since its Python session is still running.

### The app

To run it yourself, install [uv](https://docs.astral.sh/uv/) (which provides `uvx`) and these packages, then save [`penguins.csv`](https://raw.githubusercontent.com/allisonhorst/palmerpenguins/main/inst/extdata/penguins.csv) next to `app.py`:

``` bash
pip install 'chatlas[anthropic,mcp]' shinychat
```

``` python
from pathlib import Path

from chatlas import ChatAnthropic
from shiny import reactive
from shiny.express import session
from shinychat.express import Chat, page_chat

GREETING = """
## 🐧 Penguin explorer

Ask a question about 344 penguins from three species. I'll write and run the
code to answer it.

* <span class="suggestion submit" title="Find a trend">Plot bill depth against bill length, with a trend line.</span>
* <span class="suggestion submit" title="Compare groups">How does body mass differ by species and sex?</span>
* <span class="suggestion submit" title="Build a model">How well can you predict species from body measurements?</span>
"""

client = ChatAnthropic(
    system_prompt="""
    You're a data analyst. Use Python to answer questions about `penguins.csv`,
    which is in your working directory. Prefer plots (about 7x4 inches) to
    tables, and keep your answers short. Give each tool call a brief `note`
    saying what it does.
    """
)


@reactive.effect
async def _():
    # Stop this visitor's Console when they leave
    session.on_ended(client.close_async)
    await client.register_mcp_tools_async(
        command="uvx",
        args=["mcp-console", "serve"],
        cwd=Path(__file__).parent,
    )


chat = Chat("chat", client=client)

page_chat("Penguin explorer", greeting=GREETING)
```

### How it works

- **Each visitor gets their own Console.** Shiny Express runs this file once per visitor, so each one gets their own chat, which starts its own Console process. `client.close_async()` stops it when they leave.
- **Console’s session lasts as long as the chat.** Data, models, and imports stay in memory between questions.
- **[shinychat](https://posit-dev.github.io/shinychat/) knows how to display Console’s results.** Plots appear right in the conversation, with the code behind them a click away. The `note` that the system prompt asks for becomes the card’s title.

To adapt it to your own data, swap out the CSV file, the system prompt, and the greeting.

### Before you ship it

The LLM can run any code it likes, so it matters what that code can reach. Console runs it in an operating-system [sandbox](https://posit-dev.github.io/mcp-console/sandbox/), and by default:

- It **can’t** change your files or access the network.
- It **can** read any file that your app can read, including secrets.

chatlas doesn’t pass your environment variables to Console, so an API key set there stays out of reach. One stored in a file doesn’t, so block access to files like that:

``` python
args=["mcp-console", "serve", "-c", "sandbox.filesystem.deny=[.env]"]
```

A few more things to consider:

- **Version:** Console is still a preview, so pin the version you tested (e.g., `mcp-console==0.4.0`).
- **Containers:** some Linux containers [don’t allow the sandbox](https://posit-dev.github.io/mcp-console/linux_compatibility/). Console then fails to start, rather than running code without it, so try it on your host early.
- **Memory:** every visitor’s Console holds its own copy of the data.

#### Sharing a server between chats

One process per visitor is the right choice for Console, but it’s wasteful for a server that doesn’t hold any user data. In that case, register the server with one chat, and give its tools to the others:

``` python
server_chat = ChatOpenAI()
server_chat.register_mcp_tools(command="uvx", args=["mcp-server-fetch"])


def new_chat():
    chat = ChatOpenAI()
    chat.set_tools(server_chat.get_tools())
    return chat
```

Keep the first chat open for as long as the others need the tools.

> **WARNING:**
>
> Chats that share a server also share its state, so don’t do this with a server that holds user data.

## Writing your own server

If you can’t find a server that does what you need, write one with the [mcp](https://pypi.org/project/mcp/) package (or in [another language](https://modelcontextprotocol.io/docs/sdk)):

``` python
from mcp.server.mcpserver import MCPServer

app = MCPServer("my_server")


@app.tool(description="Add two numbers.")
def add(x: int, y: int) -> int:
    return x + y


if __name__ == "__main__":
    app.run()
```

Then register it like any other server:

``` python
with ChatOpenAI() as chat:
    chat.register_mcp_tools(command="python", args=["my_mcp_server.py"])
    chat.chat("What is 2 + 3?")
```

To serve it over HTTP instead, use `app.run(transport="streamable-http")`, start it with `python my_mcp_server.py`, and connect to `http://localhost:8000/mcp`.

If only your own chatlas code will use the tool, you don’t need a server: [register the function](../get-started/tools.llms.md) directly.
