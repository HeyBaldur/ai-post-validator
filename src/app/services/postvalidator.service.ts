import { Injectable } from '@angular/core';
import * as tf from '@tensorflow/tfjs';
import * as tfvis from '@tensorflow/tfjs-vis';
import postsData from '../../../public/data/posts_dataset.json';

@Injectable()
export class PostValidatorService {
  private model!: tf.Sequential;
  private wordIndex: Record<string, number> = {};
  private labelSet: string[] = [];
  private maxLen: number = 600;

  async buildModel() {
    const texts: string[] = postsData.map((p) => p.content || '');
    const labels: string[] = postsData.map((p) => p.label || 'Unknown');
    let index = 1;
    texts.forEach((text) => {
      text.split(/\s+/).forEach((word) => {
        const w = word.toLowerCase();
        if (!this.wordIndex[w]) this.wordIndex[w] = index++;
      });
    });

    const sequences = texts.map((text) =>
      text.split(/\s+/).map((word) => this.wordIndex[word.toLowerCase()] || 0)
    );

    const paddedSequences = sequences.map((seq) => {
      const arr = Array(this.maxLen).fill(0);
      for (let i = 0; i < Math.min(seq.length, this.maxLen); i++)
        arr[i] = seq[i];
      return arr;
    });

    const xs = tf
      .tensor(paddedSequences, [paddedSequences.length, this.maxLen], 'int32')
      .cast('float32');

    this.labelSet = Array.from(new Set(labels));
    const labelIndex = Object.fromEntries(this.labelSet.map((l, i) => [l, i]));

    const ys = tf
      .tensor1d(
        labels.map((l) => labelIndex[l]),
        'int32'
      )
      .cast('float32');

    this.model = tf.sequential();
    this.model.add(
      tf.layers.embedding({
        inputDim: index,
        outputDim: 16,
        inputLength: this.maxLen,
      })
    );

    this.model.add(tf.layers.flatten());
    this.model.add(
      tf.layers.dense({ units: this.labelSet.length, activation: 'softmax' })
    );

    this.model.compile({
      optimizer: 'adam',
      loss: 'sparseCategoricalCrossentropy',
      metrics: ['accuracy'],
    });

    const container = { name: 'Training Metrics', tab: 'Charts' };
    const metrics = ['loss', 'accuracy'];
    const fitCallbacks = tfvis.show.fitCallbacks(container, metrics);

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
