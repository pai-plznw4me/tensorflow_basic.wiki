tensorflow 의 tf.Module 에 해당 하는 것들이 keras 에서는 Layer 라고 생각하면 된다. 
keras Layer 를 여러개 모아놓은 것들이 Model 이라고 생각하면 된다. 

1. trainable , non_trainable, 변수 관리 기능 
2. Layer Instance 관리 기능
3. 모델끼리 이어 붙이기
4. 모델 내 layer 접근 하기

## Dynamic 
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

## Static 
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

3. 모델 이어 붙이기
```python
input_ = Input(shape=[])
dense = Dense(units=256)(input_)
model_1 = Model(input_, dense)

Dense()(model_1.output)
Model(model_1.output, )
```



4. layers 에 접근하기
4.1 모든 layers 정보 가져오기
```python
dnn = Model(input_, output_)
dnn.layers
```

4.2 특정 layer 에 이름으로 접근하기
```python
for layer in :
    print(layer)
```



4.3 trainable weights 접근 하기
```python
dnn.trainable_weights
```

4.3 non trainable weights 접근 하기
```python
dnn.non_trainable_weights
```


4.4 layer 에서 weights 정복 가져오기
```python
model = Model(input_, output_)
target_layer = model.get_layer('dense')
target_layer.get_weights()
```

4.5 model 에서 weights 정보 가져오기
```python
model = Model(input_, output_)
model.get_weights
```

4.6 model 에서 weights 변경 하기
```python
model = Model(input_, output_)
model.set_weights()

```

4.7
: 아래 코드를 통해 다 4.1~4.6 을 모두 배울수 있다. 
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

    # Manipulate weights at layer level
    # Get layer weights
    dense = Dense(256, name='dynamic')
    dense(batch_xs, tf.nn.relu)
    dense_weight = dense.get_weights()[0]
    dense_bias = dense.get_weights()[1]

    # Set layer weights
    dense.set_weights([np.zeros_like(dense_weight), np.ones_like(dense_bias)])

    # Manipulate weights at Model level
    # Get weights in model
    dnn = DNN(name='dynamic')
    _ = dnn(batch_xs)  # weights 을 생성하기 위해서는 build function 을 호출해야 함
    dense_variables = dnn.get_weights()
    print(dense_weight)
    print(dense_bias)

    # Set weights zero in model
    dnn.set_weights([np.zeros_like(var) for var in dense_variables])
    

```
