## 사용 패턴
1. custom model skeleton code
2. 일반적인 tf.keras.Model 사용법
2. dynamic input, static input
3. Model 이어 붙이기 
4. Custom Model 이어 붙이기 

### Skeleton code

```python
class Model()
  def __init__(self, init_arg, **kwargs):
    raise NotImplementedError

  def build(self, input_shape):
    raise NotImplementedError

  @tf.function
  def call(self, args1, args2):
    raise NotImplementedError

   def get_config():
    return {"init_arg":init_arg }
   
```

### Dynamic input
```python
from tensorflow.keras.layers import Layer
import tensorflow as tf
from tensorflow.keras.datasets.mnist import load_data
import numpy as np


class Dense(Layer):
    def __init__(self, out_features, **kwargs):
        super().__init__(**kwargs)
        self.out_features = out_features
        self.w, self.b = None, None

    def build(self, input_shape):
        self.w = tf.Variable(tf.random.normal([input_shape[-1], self.out_features], stddev=0.1), name='w')
        self.b = tf.Variable(tf.zeros([self.out_features]), name='b')

    @tf.function
    def call(self, inputs, activation):
        return activation(tf.matmul(inputs, self.w) + self.b)


class DNN(tf.keras.Model):
    def __init__(self, name=None, **kwargs):
        super().__init__(**kwargs)
        self.dense_1 = Dense(256)
        self.dense_2 = Dense(256)

    def call(self, x):
        x = self.dense_1(x, activation=tf.nn.relu)
        return self.dense_2(x, activation=tf.nn.relu)


if __name__ == '__main__':
    (train_xs, train_ys), (test_xs, test_ys) = load_data()
    train_xs = train_xs.reshape(-1, 784)
    batch_ys = train_ys[:6]
    batch_xs = (train_xs[:6] / 255.).astype(np.float32)

    dense = Dense(256, name='dynamic')
    print(dense(batch_xs, tf.nn.relu))

    # DNN Model
    dnn = DNN('dynamic dnn')
    print(dnn(batch_xs))
```

### Static input
```python
import tensorflow as tf
import numpy as np
from tensorflow.keras.layers import Layer
from tensorflow.keras.datasets.mnist import load_data


class Dense(Layer):
    def __init__(self, in_features, out_features, **kwargs):
        super().__init__(**kwargs)
        self.out_features = out_features
        self.in_features = in_features

        self.w = tf.Variable(tf.random.normal([self.in_features, self.out_features], stddev=0.1), name='w')
        self.b = tf.Variable(tf.zeros([self.out_features]), name='b')

    @tf.function
    def __call__(self, x, activation):
        return activation(tf.matmul(x, self.w) + self.b)


class DNN(tf.keras.Model):
    def __init__(self, name=None, **kwargs):
        super().__init__(**kwargs)

        self.dense_1 = Dense(in_features=784, out_features=256)
        self.dense_2 = Dense(in_features=256, out_features=2)

    def call(self, x):
        x = self.dense_1(x, activation=tf.nn.relu)
        return self.dense_2(x, activation=tf.nn.relu)


if __name__ == '__main__':
    (train_xs, train_ys), (test_xs, test_ys) = load_data()
    train_xs = train_xs.reshape(-1, 784)
    batch_ys = train_ys[:6]
    batch_xs = (train_xs[:6] / 255.).astype(np.float32)

    # Dense Layer
    dense = Dense(784, 256, name='static')
    print(dense(batch_xs, activation=tf.nn.relu))

    # DNN Model
    dnn = DNN('static dnn')
    print(dnn(batch_xs))


```

### 4. Custom Model 이어 붙이기 
```python
from tensorflow.keras.layers import Layer, Input
import tensorflow as tf
from tensorflow.keras.datasets.mnist import load_data
import numpy as np


class Dense(Layer):
    def __init__(self, out_features, **kwargs):
        super().__init__(**kwargs)
        self.out_features = out_features
        self.w, self.b = None, None

    def build(self, input_shape):
        self.w = tf.Variable(tf.random.normal([input_shape[-1], self.out_features], stddev=0.1), name='w')
        self.b = tf.Variable(tf.zeros([self.out_features]), name='b')

    @tf.function
    def call(self, inputs, activation):
        return activation(tf.matmul(inputs, self.w) + self.b)


class DNN1(tf.keras.Model):
    def __init__(self, name=None, **kwargs):
        super().__init__(**kwargs)
        self.dense_1 = Dense(256)
        self.dense_2 = Dense(256)

    def call(self, x):
        x = self.dense_1(x, activation=tf.nn.relu)
        return self.dense_2(x, activation=tf.nn.relu)


class DNN2(tf.keras.Model):
    def __init__(self, name=None, **kwargs):
        super().__init__(**kwargs)
        self.dense_1 = Dense(256)
        self.dense_2 = Dense(10)

    def call(self, x):
        x = self.dense_1(x, activation=tf.nn.relu)
        return self.dense_2(x, activation=tf.nn.relu)


if __name__ == '__main__':
    (train_xs, train_ys), (test_xs, test_ys) = load_data()
    train_xs = train_xs.reshape(-1, 784)
    batch_ys = train_ys[:6]
    batch_xs = (train_xs[:6] / 255.).astype(np.float32)

    dense = Dense(256, name='dynamic')

    # DNN Model
    input_ = Input(shape=(784,))
    dnn1 = DNN1('dynamic_dnn_1')
    dnn2 = DNN2('dynamic_dnn_2')

    z1 = dnn1(batch_xs)
    z2 = dnn2(z1)
    print(z2)



```