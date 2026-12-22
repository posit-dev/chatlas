# update_model_prices

``` python
update_model_prices()
```

Download the latest model prices

Updates the prices chatlas uses, so that costs (e.g., from :func:`~chatlas.token_usage`) are available for models released since your version of chatlas. The prices are saved to your user cache directory, so they also apply to future sessions; the installed package isn’t modified. Usage that :func:`~chatlas.token_usage` has already recorded without a cost isn’t updated.

chatlas never downloads prices on its own, only when you call this function.

## Returns

| Name | Type | Description |
|----|----|----|
|  | [bool](https://docs.python.org/3/builtins/functions.html#bool) | `True` if newer prices were saved, `False` if prices were already up to date. |

## Examples

``` python
import chatlas as ctl

ctl.update_model_prices()
```
