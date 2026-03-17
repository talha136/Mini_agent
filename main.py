
from abc import ABC, abstractmethod  # Abstraction: importing ABC tools
import random


# CLASS 1: ModelConfig
# OOP Concepts: Instance Attributes, Magic Method (__repr__)

class ModelConfig:
    def __init__(self, model_name, learning_rate=0.01, epochs=10):
        # INSTANCE ATTRIBUTES: each config object stores its own values
        self.model_name = model_name
        self.learning_rate = learning_rate
        self.epochs = epochs

    def __repr__(self):
        # MAGIC METHOD: defines how the object prints itself
        return f"[Config] {self.model_name} | lr={self.learning_rate} | epochs={self.epochs}"


# CLASS 2: BaseModel (Abstract Base Class)
# OOP Concepts: Abstraction (ABC), Class Attribute, Abstract Methods

class BaseModel(ABC):  # ABSTRACTION: BaseModel is an abstract class

    model_count = 0  # CLASS ATTRIBUTE: shared across all instances, tracks total models created

    def __init__(self, config: ModelConfig):
        # INSTANCE ATTRIBUTE: each model holds its own config (COMPOSITION)
        self.config = config  # COMPOSITION: BaseModel *owns* a ModelConfig instance
        BaseModel.model_count += 1  # CLASS ATTRIBUTE: increment shared counter on every new model

    @abstractmethod
    def train(self, data):
        # ABSTRACTION: forces all subclasses to implement train()
        pass

    @abstractmethod
    def evaluate(self, data):
        # ABSTRACTION: forces all subclasses to implement evaluate()
        pass

    def __repr__(self):
        # MAGIC METHOD: readable representation of any model
        return f"[Model] {self.config.model_name}"


# CLASS 3: LinearRegressionModel
# OOP Concepts: Single Inheritance, Method Overriding, super()

class LinearRegressionModel(BaseModel):  # SINGLE INHERITANCE: inherits from BaseModel

    def __init__(self, learning_rate=0.01, epochs=10):
        # COMPOSITION: create a ModelConfig object to store settings
        config = ModelConfig("LinearRegression", learning_rate, epochs)
        # super(): calls parent class (BaseModel) __init__ to initialize config and increment count
        super().__init__(config)

    def train(self, data):
        # METHOD OVERRIDING: LinearRegression's specific implementation of train()
        # INSTANCE METHOD: operates on self.config
        print(f"LinearRegression: Training on {len(data)} samples "
              f"for {self.config.epochs} epochs (lr={self.config.learning_rate})")

    def evaluate(self, data):
        # METHOD OVERRIDING: LinearRegression's specific implementation of evaluate()
        # INSTANCE METHOD: simulates MSE metric
        mse = round(random.uniform(0.01, 0.09), 3)
        print(f"LinearRegression: Evaluation MSE = {mse}")


# CLASS 4: NeuralNetworkModel
# OOP Concepts: Single Inheritance, Method Overriding, super(), Extra Instance Attribute

class NeuralNetworkModel(BaseModel):  # SINGLE INHERITANCE: inherits from BaseModel

    def __init__(self, layers=None, learning_rate=0.001, epochs=20):
        # INSTANCE ATTRIBUTE: extra attribute specific to NeuralNetwork (not in BaseModel)
        self.layers = layers if layers is not None else [64, 32, 1]
        # COMPOSITION: create a ModelConfig object
        config = ModelConfig("NeuralNetwork", learning_rate, epochs)
        # super(): calls parent class (BaseModel) __init__
        super().__init__(config)

    def train(self, data):
        # METHOD OVERRIDING: NeuralNetwork's different implementation of train()
        # INSTANCE METHOD: uses self.layers (unique to this class)
        print(f"NeuralNetwork {self.layers}: Training on {len(data)} samples "
              f"for {self.config.epochs} epochs (lr={self.config.learning_rate})")

    def evaluate(self, data):
        # METHOD OVERRIDING: NeuralNetwork evaluates differently — uses Accuracy, not MSE
        # INSTANCE METHOD
        accuracy = round(random.uniform(88.0, 95.0), 1)
        print(f"NeuralNetwork: Evaluation Accuracy = {accuracy}%")


# CLASS 5: DataLoader
# OOP Concepts: Instance Attribute, Instance Method

class DataLoader:
    def __init__(self, dataset):
        # INSTANCE ATTRIBUTE: stores the dataset
        self.dataset = dataset

    def get_data(self):
        # INSTANCE METHOD: returns the stored dataset
        return self.dataset



# CLASS 6: Trainer
# OOP Concepts: Aggregation, Polymorphism, Instance Method

class Trainer:
    def __init__(self, model: BaseModel, loader: DataLoader):
        # AGGREGATION: Trainer receives model and loader from outside (does NOT own/create them)
        self.model = model    # model is created externally and passed in
        self.loader = loader  # loader is created externally and passed in

    def run(self):
        # INSTANCE METHOD: orchestrates the full pipeline
        # POLYMORPHISM: works with ANY subclass of BaseModel (LR or NN)
        # It calls train() and evaluate() without knowing the exact model type
        print(f"\n--- Training {self.model.config.model_name} ---")
        data = self.loader.get_data()
        self.model.train(data)    # POLYMORPHISM: dispatches to the correct train()
        self.model.evaluate(data) # POLYMORPHISM: dispatches to the correct evaluate()



if __name__ == "__main__":

    # --- Create Models ---
    lr_model = LinearRegressionModel(learning_rate=0.01, epochs=10)
    nn_model = NeuralNetworkModel(layers=[64, 32, 1], learning_rate=0.001, epochs=20)

    # MAGIC METHOD (__repr__): printing config uses ModelConfig.__repr__
    print(lr_model.config)
    print(nn_model.config)

    # CLASS ATTRIBUTE: shows total models created across all instances
    print(f"Models created: {BaseModel.model_count}")

    # --- Create DataLoader (used as Aggregation in Trainer) ---
    loader = DataLoader(dataset=[1.2, 3.4, 2.1, 5.6, 4.3])

    # --- Create Trainers and Run (demonstrates Polymorphism) ---
    trainer1 = Trainer(model=lr_model, loader=loader)
    trainer1.run()  # POLYMORPHISM: calls LinearRegressionModel's train/evaluate

    trainer2 = Trainer(model=nn_model, loader=loader)
    trainer2.run()  # POLYMORPHISM: calls NeuralNetworkModel's train/evaluate

