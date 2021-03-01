# Tensorflow Eager Execution Vs Graph  
해당 포스트에서는 Tensorflow의 Eager execution 과 Graph 의 차이점을 아래 주제로 설명합니다.

- Debug 
- 변수 관리
- Tensorboard
- Computation Speed


## Debug
### Debug with Tensorflow 1.x 
`Tensorflow 2.x` 버전으로 업데이트 되면서  
`Tensorflow` 는 `Eager Excution` 이라는 `Tensorflow 1.x` 에 없던 새로운 개념을 도입합니다. 

기존의 `Tensorflow 1.x` 은 `Graph` 을 생성 한 후  
해당 그래프와 연결된 `Session` 을 생성하고 `Session` 을 통해 실행하고자 하는 `Tensor` 또는 `Operation` 을 수행해 원하는 결과를 얻는 과정을 수행 하였습니다.  
아래 에제 코드를 살펴 봅시다. 

```python
# create new graph 
g = tf.Graph()

# set graph to default graph 
# add node, tensor to graph 
with g.as_default():
  a = tf.constant(3)
  b = tf.constant(5)
  c = a + b

# create session with graph g 
sess = tf.Session(graph=g)

# get result from tensor c 
sess.run(c)
```

위 예제에서 4가지 단계로 `Tensorflow 1.x` 가 수행되는 것을 알수 있습니다. 

1. `Graph` 생성 
2. `Graph` 에 노드 및 텐서 추가
3. `Session` 생성 및 `Session`과 `Graph` 연동
4. 수행하고 자 하는 `Tensor` 수행 

하지만 `Tensorflow 1.x` 의 코드 구현 방식은 Python 의 장점을 충분히 살리지 못하는 단점이 있습니다.  
Python 은 `Interpreter` 언어로서 실행 결과를 바로바로 알수 있습니다.  
이를 통해 디버그도 매우 편하다는 장점을 가지고 있습니다.  

하지만 `Graph` 을 모두 생성한 후 `Session` 을 통해 원하는 결과를 얻어야 하는 `Tensorflow 1.x`는 
바로 바로 **결과를 확인할 수 없습니다.** 
이는 코드 디버그를 어렵게 합니다. 

![Imgur](https://i.imgur.com/X8tQeGs.png)

Tensorflow 1.x 버전에서의 Debug 방법으로 `Tensorboard` 또는 `tfdbg`을 추천합니다. 



### Debug with Tensorflow 2.x Eager Excution Mode 

Tensorflow 2.x 버전에서는 Tensorflow 1.x 의 단점을 극복하고자 [`Eager execution`](https://www.tensorflow.org/guide/eager) 기능을 기본 모드로 제공합니다.  
Eager Execution 모드는 Graph을 생성하지 않고 계산값을 바로바로 알려주는 명령형(imperative) 프로그래밍 환경입니다.  

Eager Execution 모드는 python 코드를 작동시키는 일반적인 과정과 매우 유사합니다. 
즉 한줄 한줄 바로 실행하면서 바로 결과를 확인해 볼 수 있습니다. 

```python 
a = tf.constant(3)
b = tf.constant(5)
c = a + b
```
![Imgur](https://i.imgur.com/UgB84iu.png)

그렇기에 위 그림처럼 텐서 안에 있는 값들을 바로바로 확인 가능합니다. 

## Eager Execution Vs Graph 

### Graph 
Tensorflow Graph의 모든 `노드`와 `텐서`에는 고유한 이름을 가지고 있습니다.  
```python 
tf.constant(3, name='const')
```
위 코드를 수행하게 되면 이름이 'const'인 `operation`과 이름이 'const:0' `텐서`를 만들게 됩니다.  
그렇기에 python 변수에 결과를 않아도 우리는 `tensor` 또는 `operation`을 호출 할 수 있습니다.   
아래 코드를 통해 확인해 보겠습니다. 

```python
tf.constant(3, name='const')

# tensorflow version 1.x
g = tf.get_default_graph()

# call 'const:0' tensor
g.get_tensor_by_name('const:0')

# call 'const' operation
g.get_operation_by_name('const')
```
위 코드를 보면  
Graph는 노드와 텐서에 고유한 이름을 부여하고 그 이름으로 텐서와 노드를 관리하기 때문에 
알면 굳이 파이썬 변수에 등록하지 않아도 된다는 점 입니다.   

### Eager Execution
반면 Eager Execution은 파이썬 변수를 통해 Tensor을 관리합니다. 

```
a = tf.constant(3, name='const')
```

## 



