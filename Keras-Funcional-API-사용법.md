# keras  기본 사용법

keras 기본 사용은 아래 3가지 설정으로 되어 있음

1.  input node 설정(single input, multi input)
2. layer 연결 또는 연산
3. output 설정(single output, multi output)
4. Model 생성

5. Compile (for deep learning)



## 1.  input node 설정(single input, multi input)

```python
from tensorflow.keras.layers import Input
```

### 1.1 Single Input

```python
x1 = Input(shape=[], name='x1')
```

### 1.2 Multi Input

```python
x1 = Input(shape=[], name='x1')
x2 = Input(shape=[], name='x2')
```



## 2 . 여러 layer 연결 또는 연산

### 2.1 연산

```
y = x1 + x2
```



### 2.2 여러 Layer 연결

```
input_ = Input(shape=[784])
layer1 = Desne(units=256, activation='relu')
layer2 = Desne(units=256, activation='relu')(layer1)
layer3 = Desne(units=256, activation='relu')(layer2)

```



## 3 . Output

### 3.1 single output

```
input_ = Input(shape=[784])
layer1 = Desne(units=256, activation='relu')
layer2 = Desne(units=256, activation='relu')(layer1)
layer3 = Desne(units=256, activation='relu')(layer2)

output = layer3
```



### 3.2 multi output

```
input_ = Input(shape=[784])
layer1 = Desne(units=256, activation='relu')
layer2 = Desne(units=256, activation='relu')(layer1)
layer3 = Desne(units=256, activation='relu')(layer2)

output1 = layer2
output2 = layer3
```





### Model 생성

1. single input, single output

```python
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
import tensorflow as tf

input_ = Input(shape=[784])
layer1 = Dense(units=256, activation='relu')(input_)
layer2 = Dense(units=256, activation='relu')(layer1)
layer3 = Dense(units=10, activation='relu')(layer2)
output = layer3

# model 생성 
model = Model(input_, output)

# model 실행
x = tf.zeros(shape=[1, 784])
print(model(x))
print(model.predict(x))

```

