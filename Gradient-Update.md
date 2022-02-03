# Gradient Update 

# 1 
```python

class Dense(tf.Module):
    def __init__(self, in_features, out_features, activation=None, name=None):
        self.activation = activation
        super().__init__(name=name)
        with self.name_scope:
            self.w = tf.Variable(tf.random.normal([in_features, out_features], stddev=0.1), name='w')
            self.b = tf.Variable(tf.zeros([out_features]), name='b')

    def __call__(self, x):
        y = tf.matmul(x, self.w) + self.b
        if self.activation == 'softmax':
            return tf.nn.softmax(y)
        elif self.activation == 'relu':
            return tf.nn.relu(y)
        elif self.activation is None:
            return y
        else:
            raise NotImplementedError

class SimpleDNN(tf.Module):
    def __init__(self, name):
        super().__init__(name=name)

        self.dense_1 = Dense(in_features=784, out_features=256, activation='relu')
        self.dense_2 = Dense(in_features=256, out_features=256, activation='relu')
        self.output = Dense(in_features=256, out_features=10, activation='softmax')

    def __call__(self, x):
        x = self.dense_1(x)
        x = self.dense_2(x)
        x = self.output(x)
        return x

```


```python

def train(model, x, y, optimizer):
    with tf.GradientTape() as t:
        current_loss = crossentropy(y=y, y_hat=model(x))
        # current_loss = cee(y, y_hat=model(x))
    deltas = t.gradient(current_loss, model.trainable_variables)
    lr = 0.01
    optimizer.apply_gradients(zip(deltas, model.trainable_variables))

    return current_loss
optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)
loss = train(simple_dnn, batch_xs, batch_ys, optimizer)
```

# 2


```python

def train(model, x, y):

    # get gradient
    with tf.GradientTape() as t:
        current_loss = crossentropy(y=y, y_hat=model(x))
    deltas = t.gradient(current_loss, model.trainable_variables)

    # update weights 
    lr = 0.01
    var.assign_sub(lr * delta) for var, delta in zip(model.trainable_variables, deltas)]

    return current_loss

optimizer = [var.assign_sub(lr * delta) for var, delta in zip(model.trainable_variables, deltas)]
loss = train(simple_dnn, batch_xs, batch_ys, optimizer)
```
