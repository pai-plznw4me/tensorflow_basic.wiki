![cross_entropy](https://user-images.githubusercontent.com/47386996/152341446-5ad8ee20-ccf0-456a-934e-2841d229ddd6.png)

# Tensorflow 
## Low api
```python
def crossentropy(y, y_hat):
    y = tf.clip_by_value(y, 1e-15, 0.99)
    y_hat = tf.clip_by_value(y_hat, 1e-15, 0.99)
    cee = tf.math.reduce_sum(-(y * tf.math.log(y_hat)), axis=1)
    mean_cee = tf.reduce_mean(cee)
    return mean_loss
```


## High api
```python
def cee(y, y_hat):
    return tf.reduce_mean(tf.nn.softmax_cross_entropy_with_logits(labels=y, logits=y_hat))
```


## Keras
```python
cce = tf.keras.losses.CategoricalCrossentropy()
cce(y_true, y_pred).numpy()
```