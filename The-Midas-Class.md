
This page serves as the primary guide to the components of Midas.


-----------------
<a name="top"/>  

#### Contents 
[Class Overview](#class_overview)   
[A Note on VAE Functionality](#vae_functionality)    
[Code Example](#code_ex)  
[Model Hyperparamers](#guide_1)  
[Data Matching](#guide_2)  
[Training Hyperparameters](#guide_3)  
[Imputation Generation](#guide_4)  
[VAE-specific Methods](#guide_5)  
[Misc/Utility Functions](#guide_6)

------------------

<a name="class_overview"/>

### Class Overview  
[(Back to top)](#top)

Midas is implemented as a class similar (though not identical) to Sklearn. Due to the number of hyperparameters which can be specified by a user, the procedure is broken down into model-instantiation params (i.e. the call to .\_\_init\_\_() ), data specific params (i.e. the call to .build_model() ) and training loop params (i.e. the call to .train_model() ). Finally, there exists  a variety of ways to extract imputations, varying from a bulk generation into a list of imputed datasets to building a generator which yields an imputed dataset on each loop iteration. This order must be obeyed. Attempting to train the model before it is built, or generate imputations before training the model, will raise an error.

Many hyperparameters exist for either planned expansions or debugging. These parameters are not designed for use by end-users, and will be documented in a separate page.

Midas is built to integrate solely with Pandas. This enables better indexing and data manipulation.

<a name="vae_functionality"/>

### A Note on VAE Functionality  
[(Back to top)](#top)

The [variational autoencoder (VAE)](https://arxiv.org/abs/1312.6114) is a modification to a conventional autoencoder which leverages variational inference to improve semi-supervised learning. Rather than encoding a vector into a compressed hidden state, the variational autoencoder maps a vector into an isotropic distribution which can be efficiently sampled and explored. This distribution can then be sampled either independently or conditional on some input. The VAE component of Midas was added on request of a user looking to generate "new observations" as part of an inferential check.

Beyond generating samples based on a learned latent distribution, VAEs are also particularly well-suited for dimensionality reduction due to yielding a robust latent representation. Finally, by 'sweeping' samples through the latent space in a non-random manner, distinct regions of covariance can be explored.

Users looking to leverage this capacity are advised to familiarise themselves with VAEs before attempting to make inferences based on generated samples. [This blog post](http://kvfrans.com/variational-autoencoders-explained/) provides a good starting point, and many similar blogs (of varying technicality) have been penned for the non-expert.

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
    individual_outputs= False,
    manual_outputs= False,
    output_structure= [16, 16, 32],
    dropout_level = 0.5,
    weight_decay = 'default',
    act = tf.nn.elu, 
    # VAE specific parameters
    vae_layer= False, 
    latent_space_size = 4,
    vae_alpha = 1.0
    )
```
<a name="guide_2"/>

### Data Matching
[(Back to top)](#top)

```python
Midas().build_model(
    imputation_target,
    categorical_columns= None,
    softmax_columns= None,
    unsorted= True,
    additional_data = None,
    verbose= True,
    )
```

<a name="guide_3"/>

### Training Hyperparameters
[(Back to top)](#top)

```python
Midas().train_model(
    training_epochs= 100,
    verbose= True,
    verbosity_ival= 1,
    excessive= False
    )
```

<a name="guide_4"/>

### Imputation Generation
[(Back to top)](#top)

```python
Midas().generate_samples(
    m= 50,
    verbose= True
    )
Midas().yield_samples(
    m= 50,
    verbose= True
    )
Midas().batch_generate_samples(
    m= 50,
    b_size= 256,
    verbose= True
    )
Midas().batch_yield_samples(
    m= 50,
    b_size= 256,
    verbose= True
    )
```

<a name="guide_5"/>

### VAE-specific Methods
```python
Midas().inputs_to_z(
    b_size= 256,
    verbose= True
    )
```

```python
Midas().sample_from_z(
    sample_size= 256,
    verbose= True
    )
```

```python
Midas().transform_from_z(
    data,
    b_size= 256,
    verbose= True
    )
```

<a name="guide_6"/>

### Misc/Utility Functions
[(Back to top)](#top)

```python
Midas().overimpute(
    spikein = 0.1,
    training_epochs= 100,
    report_ival = 10,
    report_samples = 32,
    plot_all= True,
    verbose= True,
    verbosity_ival= 1,
    spike_seed= 42,
    cont_kdes = False,
    excessive= False
    )
```

```python
Midas().change_imputation_target(
    new_target,
    additional_data= None
    )
```
