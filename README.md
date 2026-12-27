# Lane detection

A Streamlit app that marks lane lines on a road video and lets you download the result.

## How it works

1. Convert each frame to grayscale, equalise the histogram and blur it
2. Find edges with the Canny detector
3. Keep only the road area ahead, using a trapezoid mask
4. Find line segments with a Hough transform
5. Average the left and right segments, weighted by length, and smooth them over the last 10 frames

## Run it

```bash
git clone https://github.com/gauravyadav016-png/Lane_Detection.git
cd Lane_Detection
pip install streamlit numpy opencv-python "moviepy<2"
streamlit run app.py
```

Open `http://localhost:8501`, upload an MP4 (`lane.mp4` is included), click **Process Video** and download the output.

## Input sample

https://github.com/gauravyadav016-png/Lane_Detection/assets/77223217/b86a95f3-3fd4-479c-81c9-8f72324f35f3

## Output sample

https://github.com/gauravyadav016-png/Lane_Detection/assets/77223217/95c00d01-db03-4af7-ab4a-830835ff6c40

## Limits

Lanes are drawn as straight lines inside a fixed region, so sharp bends and different camera positions are not handled.

## License

MIT. See [LICENSE](LICENSE).
