<a name="top"/>  

#### Contents 
[Class Overview](#class_overview)  
[Code Example](#code_ex)  
[Model Hyperparamers](#guide_1)  
[Data Matching](#guide_2)  
[Training Hyperparameters](#guide_3)  
[Imputation Generation](#guide_4)  
[Misc/Utility Functions](#guide_5)  

<a name="class_overview"/>

### Class Overview  
[(Back to top)](#top)

Midas is implemented as a class similar (though not identical) to Sklearn. Due to the number of hyperparameters which can be specified by a user, the procedure is broken down into model-instantiation params (i.e. the call to .\_\_init\_\_() ), data specific params (i.e. the call to .build_model() ) and training loop params (i.e. the call to .train_model() ). Finally, there exists  a variety of ways to extract imputations, varying from a bulk generation into a list of imputed datasets to building a generator which yields an imputed dataset on each loop iteration.

Many hyperparameters exist for either planned expansions or debugging. These parameters are not designed for use by end-users, and will be documented in a separate page.

Midas is built to integrate solely with Pandas. This enables better indexing and data manipulation.

<a name="code_ex"/>

### Code Example
[(Back to top)](#top)

The standard workflow for using Midas is as follows:

```python
import pandas as pd
from midas import Midas

df = pd.read_csv('/path/to/file/containing/missing/data.csv')

# Convert categorical columns, normalise data
cats = pd.get_dummies(df['categorical_column'])
df.drop('categorical_column', axis=1, inplace=True)
norm_mean = df.mean()
norm_std = df.std()
df = df.sub(norm_mean).div(norm_std)
df = pd.concat([df, cats], axis=1)

# Build a two layer neural network with 128 units
imputer = Midas([128, 128])
# Match data to the model
imputer.build_model(df, categorical_columns = [cats.columns])
# Train model. Model complexity is generally assessed here before training
# by means of the .overimpute() method
imputer.train_model(training_epochs= 50)

# Generate 5 imputations
imputer.generate_imputations(m=5)

# Conduct inference on each imputation
for item in imputer.output_list:
  # inference code goes here
```

The rest of the guide will be broken into the broad sections outlined above, followed by miscellaneous methods.

<a name="guide_1"/>

### Model Hyperparamers
[(Back to top)](#top)
```python
Midas(
    layer_structure= [256, 256, 256],
    learn_rate= 1e-4,
    input_drop= 0.8, train_batch = 16,savepath= 'tmp/MIDAS',
    seed= None,
    output_layers= 'reversed',
    vae_layer= False,
    individual_outputs= False,
    manual_outputs= False,
    output_structure= [16, 16, 32],
    latent_space_size = 4,
    dropout_level = 0.5,
    weight_decay = 'default',
    vae_alpha = 1.0,
    act = tf.nn.elu
)
```
<a name="guide_2"/>

### Data Matching
[(Back to top)](#top)

<a name="guide_3"/>

### Training Hyperparameters
[(Back to top)](#top)

<a name="guide_4"/>

### Imputation Generation
[(Back to top)](#top)

<a name="guide_5"/>

### Misc/Utility Functions
[(Back to top)](#top)