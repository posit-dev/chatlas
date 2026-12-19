# Round

``` python
Round()
```

A logical round of conversation.

A `Round` groups a user [`Turn`](https://posit-dev.github.io/chatlas/reference/Turn.html#chatlas.Turn) with the assistant and tool-result turns that follow it – i.e., everything that happens in response to one user message, including any tool-calling loop. Rounds are an alternative, read-only view of a [`Chat`](https://posit-dev.github.io/chatlas/reference/Chat.html#chatlas.Chat)’s flat turn history: use [`get_rounds`](https://posit-dev.github.io/chatlas/reference/Chat.html#chatlas.Chat.get_rounds) and [`get_last_round`](https://posit-dev.github.io/chatlas/reference/Chat.html#chatlas.Chat.get_last_round) to retrieve them. Nothing is duplicated or re-derived – a `Round`’s turns are the same `Turn` objects held by the chat.

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| input |  | The input-side turns that begin the round: the turns between the end of the previous round and the user turn that triggered this one. In the common case this is a single user turn, but a system turn immediately preceding it is folded in here too. | *required* |
| response |  | The assistant and tool-result turns that followed `input`. | *required* |

## See Also

- [`Turn`](https://posit-dev.github.io/chatlas/reference/Turn.html#chatlas.Turn): The flat, provider-facing representation that `Round`s are derived from.

## Attributes

| Name                                | Description                      |
|-------------------------------------|----------------------------------|
| [complete](#chatlas.Round.complete) | Whether this round has finished. |
