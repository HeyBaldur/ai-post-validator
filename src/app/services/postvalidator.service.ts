import { Injectable } from '@angular/core';
import * as tf from '@tensorflow/tfjs';
import * as tfvis from '@tensorflow/tfjs-vis';
import postsData from '../../../public/data/posts_dataset.json';

// Marks the class as an injectable service for Angular's dependency injection system
@Injectable()
export class PostValidatorService {
  // Private property to hold the TensorFlow.js Sequential model
  private model!: tf.Sequential;
  // Dictionary to map words to unique indices for tokenization
  private wordIndex: Record<string, number> = {};
  // Array to store unique labels from the dataset
  private labelSet: string[] = [];
  // Maximum length for padded sequences (fixed input size for the model)
  private maxLen: number = 600;

  // Asynchronously builds and trains the machine learning model
  async buildModel() {
    // Extract text content from posts, defaulting to empty string if undefined
    const texts: string[] = postsData.map((p) => p.content || '');
    // Extract labels from posts, defaulting to 'Unknown' if undefined
    const labels: string[] = postsData.map((p) => p.label || 'Unknown');
    // Initialize index for word tokenization
    let index = 1;
    // Build word index by assigning unique indices to each word
    texts.forEach((text) => {
      text.split(/\s+/).forEach((word) => {
        const w = word.toLowerCase();
        if (!this.wordIndex[w]) this.wordIndex[w] = index++;
      });
    });

    // Convert texts to sequences of word indices
    const sequences = texts.map((text) =>
      text.split(/\s+/).map((word) => this.wordIndex[word.toLowerCase()] || 0)
    );
    // Pad sequences to a fixed length (maxLen) with zeros
    const paddedSequences = sequences.map((seq) => {
      const arr = Array(this.maxLen).fill(0);
      for (let i = 0; i < Math.min(seq.length, this.maxLen); i++)
        arr[i] = seq[i];
      return arr;
    });

    // Create input tensor from padded sequences, cast to float32
    const xs = tf
      .tensor(paddedSequences, [paddedSequences.length, this.maxLen], 'int32')
      .cast('float32');

    // Create a unique set of labels and map them to indices
    this.labelSet = Array.from(new Set(labels));
    const labelIndex = Object.fromEntries(this.labelSet.map((l, i) => [l, i]));

    // Create output tensor from label indices, cast to float32
    const ys = tf
      .tensor1d(
        labels.map((l) => labelIndex[l]),
        'int32'
      )
      .cast('float32');

    // Initialize a sequential neural network model
    this.model = tf.sequential();
    // Add an embedding layer to convert word indices to dense vectors
    this.model.add(
      tf.layers.embedding({
        inputDim: index,
        outputDim: 16,
        inputLength: this.maxLen,
      })
    );
    // Flatten the embedding output for the dense layer
    this.model.add(tf.layers.flatten());
    // Add a dense layer with softmax activation for classification
    this.model.add(
      tf.layers.dense({ units: this.labelSet.length, activation: 'softmax' })
    );
    // Compile the model with Adam optimizer and sparse categorical crossentropy loss
    this.model.compile({
      optimizer: 'adam',
      loss: 'sparseCategoricalCrossentropy',
      metrics: ['accuracy'],
    });

    // Set up a container for visualizing training metrics using tfjs-vis
    const container = { name: 'Training Metrics', tab: 'Charts' };
    const metrics = ['loss', 'accuracy'];
    const fitCallbacks = tfvis.show.fitCallbacks(container, metrics);

    // Train the model for 10 epochs with batch size of 8, using visualization callbacks
    await this.model.fit(xs, ys, {
      epochs: 10,
      batchSize: 8,
      callbacks: fitCallbacks,
    });
  }

  // Downloads the trained model as files
  async downloadModel() {
    // Check if the model exists
    if (this.model) {
      // Save the model to the browser's download directory
      await this.model.save('downloads://post-validator-model');
      console.log('Model files have been downloaded.');
    } else {
      console.error('Model not yet trained or loaded.');
    }
  }

  // Downloads auxiliary files (word index and label set) as JSON
  async downloadAuxFiles() {
    // Check if wordIndex and labelSet are defined
    if (this.wordIndex && this.labelSet) {
      // Create a Blob for wordIndex and trigger download
      const wordIndexBlob = new Blob([JSON.stringify(this.wordIndex)], {
        type: 'application/json',
      });
      const wordIndexUrl = URL.createObjectURL(wordIndexBlob);
      const a1 = document.createElement('a');
      a1.href = wordIndexUrl;
      a1.download = 'word-index.json';
      a1.click();

      // Create a Blob for labelSet and trigger download
      const labelSetBlob = new Blob([JSON.stringify(this.labelSet)], {
        type: 'application/json',
      });
      const labelSetUrl = URL.createObjectURL(labelSetBlob);
      const a2 = document.createElement('a');
      a2.href = labelSetUrl;
      a2.download = 'label-set.json';
      a2.click();

      console.log('wordIndex y labelSet descargados.');
    } else {
      console.error('wordIndex o labelSet no están definidos.');
    }
  }

  // Predicts the label for a given post content
  async predict(postContent: string) {
    // Convert input text to a sequence of word indices
    const seq = postContent
      .split(/\s+/)
      .map((w) => this.wordIndex[w.toLowerCase()] || 0);
    // Pad the sequence to maxLen with zeros
    const arr = Array(this.maxLen).fill(0);
    for (let i = 0; i < Math.min(seq.length, this.maxLen); i++) arr[i] = seq[i];
    // Create input tensor for prediction
    const input = tf.tensor2d([arr], [1, this.maxLen]);
    // Run prediction using the model
    const prediction = this.model.predict(input) as tf.Tensor;
    // Get the index of the highest probability
    const index = prediction.argMax(-1).dataSync()[0];
    // Return the corresponding label or 'Unknown' if not found
    return this.labelSet[index] || 'Unknown';
  }
}
