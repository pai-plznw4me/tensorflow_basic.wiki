Keras Model 은 여러개의 Layer 을 하나로 모듈로 관리할 수 있도록 편리한 기능을 제공하는 class 이다.  
Keras Model은 tf.Variable 의 관리 및 Keras Layer 을 쉽게 관리 할 수 있는 여러가지 기능을 제공한다.   
Model 생성 방법에 따른 분류로 `Functional Model API` 와 `Custom Model API` 로 나눌수 있다.  

<details> 
<summary>기본코드</summary>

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
</details>


<details> 
<summary>1. tf.Variables 관리</summary>

- keras.Model 내 생성된 변수 관리

1.1 trainable weights 접근 하기
```python
model = Model(input_, output_)
dnn.trainable_weights
```

1.2 non trainable weights 접근 하기
```python
model = Model(input_, output_)
dnn.non_trainable_weights
```

1.3 model 에서 weights 값 가져오기
```python
model = Model(input_, output_)
model.get_weights()
```

1.4 model 에서 weights 값 변경 하기
```python
model = Model(input_, output_)
model.set_weights(model.get_weights())
```
</details> 


<details>
<summary> 2. Keras Layer 관리 </summary>

2.1 모든 layers 정보 가져오기
```python
dnn = Model(input_, output_)
dnn.layers
```

2.2 특정 layer 에 이름으로 접근하기
```python
dnn.get_layer('dense')
```
</details>

<details>
<summary> 3. build() 을 활용한 weight 초기 생성 기능 </summary>

[Keras model pattern> Dynamic input 참조](https://github.com/pai-plznw4me/tensorflow_basic/wiki/Keras-model-pattern#dynamic-input)
</details>

<details>
<summary> 4. get_config, from_config 을 활용한 model clone 기능 </summary>

```python
dnn = Model(input_, output_)
config = dnn.get_config()
Model.from_config(config)
```

</details>

<details>
<summary> 5. 모델 이어 붙이기 </summary>

[Keras model pattern](https://github.com/pai-plznw4me/tensorflow_basic/wiki/Keras-model-pattern)

4. Model 이어 붙이기
5. Custom Model 이어 붙이기 

</details>

