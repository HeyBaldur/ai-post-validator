import { Component, OnInit } from '@angular/core';
import { RouterOutlet } from '@angular/router';
import { PostValidatorService } from './services/postvalidator.service';
import { FormsModule } from '@angular/forms'; // <-- Add this import
import { CommonModule } from '@angular/common';

@Component({
  selector: 'app-root',
  imports: [RouterOutlet, FormsModule, CommonModule],
  templateUrl: './app.component.html',
  styleUrl: './app.component.scss',
  standalone: true,
  providers: [PostValidatorService],
})
export class AppComponent implements OnInit {
  public postContent: string = ''; // Holds the textarea's content
  public predictionResult: string = ''; // Displays the prediction result
  public isModelReady: boolean = false;

  constructor(private postValidatorService: PostValidatorService) {}

  async ngOnInit() {
    console.log('Building and training the model...');
    await this.postValidatorService.buildModel();
    console.log('Model trained and ready!');
    this.isModelReady = true;
  }

  async downloadModel() {
    await this.postValidatorService.downloadModel();
    await this.postValidatorService.downloadAuxFiles();
  }

  async validatePost() {
    if (this.isModelReady && this.postContent.trim()) {
      this.predictionResult = 'Predicting...';
      const predictedLabel = await this.postValidatorService.predict(
        this.postContent
      );
      this.predictionResult = `The predicted label is: ${predictedLabel}`;
    } else if (!this.postContent.trim()) {
      this.predictionResult = 'Please enter some text to validate.';
    }
  }
}
