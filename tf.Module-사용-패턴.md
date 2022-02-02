# tf.Module

딥러닝 모델이 복잡해지면 관리해야 할 변수들이 많아집니다. 

이런 변수들을 효율적으로 관리하기 위해 tf.Module 을 사용합니다. 

tf.Module 들을 상속받은 클래스 내 모든 tf.Variables 들을 하나의 변수에 관리 할 수 있습니다.

### 사용 패턴 1

 입력 변수 shaep가 고정인 경우

```python
class Dense(tf.Module):
    def __init__(self, in_features, out_features, name=None):
        super().__init__(name=name)
        self.w = tf.Variable(
            tf.random.normal([in_features, out_features]), name='w')
        self.b = tf.Variable(tf.zeros([out_features]), name='b')

    def __call__(self, x):
        y = tf.matmul(x, self.w) + self.b
        return tf.nn.relu(y)


class SimpleDNN(tf.Module):
    def __init__(self, name):
        super().__init__(name=name)

        self.dense_1 = Dense(in_features=3, out_features=3)
        self.dense_2 = Dense(in_features=3, out_features=2)

    def __call__(self, x):
        x = self.dense_1(x)
        return self.dense_2(x)

```

SimpleDNN 안에 2개의 DNN class 에서 생성된 tf.Variable 들을 
SimpleDNN instance 내 `variables` 변수에서 관리 합니다. 

그 이외에도 `submodules`,` trainable_variable` ,` non_trainable_variable` attribute 가 있습니다. 

```python
if __name__ == '__main__':
    simple_dnn = SimpleDNN(name='simple_dnn')
    print('Submodule')
    [print(submodule) for submodule in simple_dnn.submodules]

    print('Variable')
    [print(variable) for variable in simple_dnn.variables]

    print('Trainable variable')
    [print(trainable_variable) for trainable_variable in simple_dnn.trainable_variables]

    print('Non trainable variable')
    [print(non_trainable_variable) for non_trainable_variable in simple_dnn.non_trainable_variables]
```



### 사용 패턴 2

입력 shape 가 동적인 상황에서도 위 모듈을 사용할 수 있습니다. 

```python
class FlexibleDenseModule(tf.Module):
    def __init__(self, out_features, name=None):
        super().__init__(name=name)
        self.is_built = False
        self.out_features = out_features

    def __call__(self, x):
        if not self.is_built:
            self.w = tf.Variable(
                tf.random.normal([x.shape[-1], self.out_features]), name='w')
            self.b = tf.Variable(tf.zeros([self.out_features]), name='b')
            self.is_built = True

        y = tf.matmul(x, self.w) + self.b
        return tf.nn.relu(y)

```



### 사용 패턴 3

: 변수(tf.Variable) 에 계층적인 이름을 부여할 때

```python
@tf.Module.with_name_scope
```

위 method 을 사용해 이름을 부여

1. tensor, operator 을 group 화해 시각화 할 시
2. 계층적인(hierarchies) 변수 관리를 하고 싶을 때 



2가지 방법을 통해 변수를 관리할수 있는데 

1. `tf.name_scope(name=)` 

   ```python
   class Dense(tf.Module):
       def __init__(self, in_features, out_features, name=None):
           super().__init__(name=name)
           with tf.name_scope(name=name):
               self.w = tf.Variable(
                   tf.random.normal([in_features, out_features]), name='w')
               self.b = tf.Variable(tf.zeros([out_features]), name='b')
   
       def __call__(self, x):
           y = tf.matmul(x, self.w) + self.b
           return tf.nn.relu(y)
   
   ```

   

2. `tf.Module.name_scope`

   ```python
   class MLP(tf.Module):
     def __init__(self, input_size, sizes, name=None):
       super(MLP, self).__init__(name=name)
       self.layers = []
       with self.name_scope:
         for size in sizes:
           self.layers.append(Dense(input_dim=input_size, output_size=size))
           input_size = size
     @tf.Module.with_name_scope
     def __call__(self, x):
       for layer in self.layers:
         x = layer(x)
       return x
   ```

   변수만 묶을 건지 연산자 까지 모두 name_scope 에 묶을건지 결정 할 수 있다. 

   다만 해당 방법은 모두 Module 이름으로 묶여진다는 단점이 있다. 

   해당 이유는 이름 생성 시기 때문이다. 자세한 내용은 아래 [tensorflow issue](https://github.com/tensorflow/tensorflow/issues/28249) 을 살펴 보자










# Reference 

[tf.Module guide (official)](