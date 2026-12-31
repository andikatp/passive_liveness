# Passive Liveness example

Run the Flutter app on an Android device with Google Play services or on iOS. The example uses `image_picker` for camera and gallery access. The package itself has no picker dependency.

From the repository root, run

```sh
cd example
flutter pub get
flutter run
```

Choose **Take a selfie** or **Choose a photo**. For a simulator without a camera, choose a photo from its library. The app shows the photo, a liveness estimate, the model score and processing time. You can select another photo without restarting the app.

[The example code](lib/main.dart) reuses one detector. It analyzes the whole image without detecting a face. Use an image with one centered face and even lighting. See the [package guide](../README.md) for live streams and optional face boxes.
