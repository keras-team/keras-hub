from keras_hub.src.utils.tensor_utils import in_tf_function


class _TFOrPythonCallMixin:
    """`call()` shared by the unified image, video and audio converters.

    Dispatches on `in_tf_function()` rather than `_use_tf_workflow()` so eager
    variable-size lists, tuples and nested frame lists bypass
    `@preprocessing_function` input coercion.
    """

    def call(self, inputs):
        if in_tf_function():
            return self._call_tf(inputs)
        return self._call_python(inputs)
