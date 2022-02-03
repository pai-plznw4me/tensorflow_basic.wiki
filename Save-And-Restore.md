Tensorflow 에서 저장해야 할 것들은 크게 2가지가 있습니다. 
Graph(Operation, Tenor), Variable 

# Checkpoint 
오직 `Variable` 내 value 만 저장합니다. Graph 는 저장 하지 않습니다. 
```
Checkpoints are just the weights
```
## Save
```python
batch_xs = [[0.1, 0.2]]
dense = Dense(2, 2, 'relu')
print(dense(batch_xs))

chkp_path = 'chk_point'
checkpoint = tf.train.Checkpoint(model=dense)
checkpoint.write(chkp_path)
```

## Load
```python
chkp_path = 'chk_point'
dense = Dense(2, 2, 'relu')
checkpoint = tf.train.Checkpoint(model=dense)
checkpoint.restore(chkp_path)

batch_xs = [[0.1, 0.2]]
print(dense(batch_xs))
```
# Reference 
[official guide](https://www.tensorflow.org/guide/intro_to_modules)
