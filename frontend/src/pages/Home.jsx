import { useState, useRef, useCallback, useEffect } from 'react';
import Webcam from 'react-webcam';
import axios from 'axios';
import { Upload, Camera, ArrowDown } from 'lucide-react';

const API_URL = import.meta.env.VITE_API_URL || "http://localhost:8000";

function Home() {
  const [imagePreview, setImagePreview] = useState(null);
  const [selectedFile, setSelectedFile] = useState(null);
  const [results, setResults] = useState(null);
  const [isWebcamActive, setIsWebcamActive] = useState(false);
  const [isAnalyzing, setIsAnalyzing] = useState(false);

  // Track if we are in "Live Scanner" mode
  const [isLiveMode, setIsLiveMode] = useState(false);
  const [isFaceDetected, setIsFaceDetected] = useState(false);
  // State to toggle showing all 40 attributes or just the confident ones
  const [showAllAttributes, setShowAllAttributes] = useState(false);
  const canvasRef = useRef(null);
  const faceDetectorRef = useRef(null);
  const requestRef = useRef(null); // Keeps track of our animation loop

  const webcamRef = useRef(null);
  const liveIntervalRef = useRef(null); // Keeps track of our timer
  const isLiveRequestInFlightRef = useRef(false);
  const isLiveModeRef = useRef(false);
  const lastFaceDetectedRef = useRef(false);
  const lastLiveErrorAtRef = useRef(0);
  const lastDetectTimestampRef = useRef(0);
  const objectUrlRef = useRef(null);
  const activeAbortControllerRef = useRef(null);
  const scanSessionRef = useRef(0);

  useEffect(() => {
    isLiveModeRef.current = isLiveMode;
  }, [isLiveMode]);

  const abortActiveRequest = useCallback(() => {
    scanSessionRef.current += 1;
    if (activeAbortControllerRef.current) {
      activeAbortControllerRef.current.abort();
      activeAbortControllerRef.current = null;
    }
    isLiveRequestInFlightRef.current = false;
    setIsAnalyzing(false);
  }, []);

  useEffect(() => {
    return () => {
      abortActiveRequest();
      if (objectUrlRef.current) {
        URL.revokeObjectURL(objectUrlRef.current);
      }
    };
  }, [abortActiveRequest]);

  const handleImageUpload = (event) => {
    const file = event.target.files?.[0];
    if (file) {
      abortActiveRequest();
      if (objectUrlRef.current) {
        URL.revokeObjectURL(objectUrlRef.current);
      }
      const imageUrl = URL.createObjectURL(file);
      objectUrlRef.current = imageUrl;
      setImagePreview(imageUrl);
      setSelectedFile(file);
      setResults(null);
      setIsWebcamActive(false);
      setIsLiveMode(false);
      setShowAllAttributes(false);
    }
    // Allow re-uploading the same file consecutively
    event.target.value = "";
  };

  const base64ToFile = (base64String, filename) => {
    const arr = base64String.split(',');
    const mime = arr[0].match(/:(.*?);/)[1];
    const bstr = atob(arr[1]);
    let n = bstr.length;
    const u8arr = new Uint8Array(n);
    while (n--) {
      u8arr[n] = bstr.charCodeAt(n);
    }
    return new File([u8arr], filename, { type: mime });
  };
  // Initialize MediaPipe FaceDetector on load
  useEffect(() => {
    const initializeFaceDetector = async () => {
      try {
        // Dynamically import the MediaPipe ES Module (.mjs) straight from the CDN
        const { FilesetResolver, FaceDetector } = await import(
          "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/vision_bundle.mjs"
        );

        const vision = await FilesetResolver.forVisionTasks(
          "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/wasm"
        );
        faceDetectorRef.current = await FaceDetector.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: `https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite`,
            delegate: "CPU"
          },
          runningMode: "VIDEO"
        });
        console.log("MediaPipe FaceDetector loaded!");
        fetch(`${API_URL}/health`).catch(() => {});
      } catch (error) {
        console.error("Error loading MediaPipe:", error);
      }
    };
    initializeFaceDetector();
  }, []);


  const capturePhoto = useCallback(() => {
    const imageSrc = webcamRef.current?.getScreenshot();
    if (!imageSrc) return;

    const captureSession = scanSessionRef.current;

    // Create an image element to mirror it horizontally
    // so it matches what the user sees in the mirrored webcam feed
    const img = new Image();
    img.onload = () => {
      // Ignore if user already closed camera or uploaded another image while decoding
      if (captureSession !== scanSessionRef.current) return;

      const canvas = document.createElement("canvas");
      canvas.width = img.width;
      canvas.height = img.height;
      const ctx = canvas.getContext("2d");

      // Mirror the image
      ctx.translate(canvas.width, 0);
      ctx.scale(-1, 1);
      ctx.drawImage(img, 0, 0);

      const mirroredSrc = canvas.toDataURL("image/jpeg");

      abortActiveRequest();
      if (objectUrlRef.current) {
        URL.revokeObjectURL(objectUrlRef.current);
        objectUrlRef.current = null;
      }
      setImagePreview(mirroredSrc);
      const file = base64ToFile(mirroredSrc, 'webcam_photo.jpg');
      setSelectedFile(file);
      setIsWebcamActive(false);
      setIsLiveMode(false); // Stop the animation loop!
      setResults(null);
      setShowAllAttributes(false);
    };
    img.src = imageSrc;
  }, [abortActiveRequest]);

  const getAnalyzeErrorMessage = (error) => {
    if (error.response?.data?.error) {
      return error.response.data.error;
    }
    if (error.response) {
      return `Server returned an error (${error.response.status}). Please try again.`;
    }
    return "Backend is waking up or unreachable. Please wait ~30-60 seconds and try again.";
  };

  // Standard Manual Analysis (For Uploads / Single Photos)
  const handleAnalyze = async () => {
    if (!selectedFile || isAnalyzing) return;
    abortActiveRequest();
    const requestSession = scanSessionRef.current;
    const controller = new AbortController();
    activeAbortControllerRef.current = controller;
    setIsAnalyzing(true);

    const formData = new FormData();
    formData.append("file", selectedFile);

    try {
      const response = await axios.post(`${API_URL}/analyze`, formData, {
        headers: { "Content-Type": "multipart/form-data" },
        timeout: 90000,
        signal: controller.signal,
      });
      if (requestSession === scanSessionRef.current) {
        setResults(response.data);
      }
    } catch (error) {
      if (axios.isCancel(error) || error.name === "CanceledError") return;
      console.error("Error analyzing:", error);
      if (requestSession === scanSessionRef.current) {
        setResults({ error: getAnalyzeErrorMessage(error) });
      }
    } finally {
      if (activeAbortControllerRef.current === controller) {
        activeAbortControllerRef.current = null;
      }
      if (requestSession === scanSessionRef.current) {
        setIsAnalyzing(false);
      }
    }
  };

  // Silent Analysis function for the Live Loop
  const performLiveAnalysis = useCallback(async (imageSrc) => {
    if (isLiveRequestInFlightRef.current || !isLiveModeRef.current) return;
    if (Date.now() - lastLiveErrorAtRef.current < 4000) return;

    const requestSession = scanSessionRef.current;
    const controller = new AbortController();
    activeAbortControllerRef.current = controller;
    isLiveRequestInFlightRef.current = true;

    const file = base64ToFile(imageSrc, 'live_frame.jpg');
    const formData = new FormData();
    formData.append("file", file);

    try {
      const response = await axios.post(`${API_URL}/analyze`, formData, {
        headers: { "Content-Type": "multipart/form-data" },
        timeout: 90000,
        signal: controller.signal,
      });
      if (isLiveModeRef.current && requestSession === scanSessionRef.current) {
        setResults(response.data);
      }
    } catch (error) {
      if (axios.isCancel(error) || error.name === "CanceledError") return;
      console.error("Live analysis failed:", error);
      lastLiveErrorAtRef.current = Date.now();
      if (isLiveModeRef.current && requestSession === scanSessionRef.current) {
        setResults({ error: getAnalyzeErrorMessage(error) });
      }
    } finally {
      if (activeAbortControllerRef.current === controller) {
        activeAbortControllerRef.current = null;
      }
      isLiveRequestInFlightRef.current = false;
    }
  }, []);

  // The React Loop Engine!
  useEffect(() => {
    if (isLiveMode) {
      console.log("Starting Live Scanner...");
      lastLiveErrorAtRef.current = 0;
      let lastVideoTime = -1;

      // --- THE FAST LOOP: In-Browser Drawing ---
      const renderLoop = () => {
        try {
          if (webcamRef.current && webcamRef.current.video && faceDetectorRef.current && canvasRef.current) {
            const video = webcamRef.current.video;
            const natW = video.videoWidth;
            const natH = video.videoHeight;

            if (video.readyState >= 2 && natW > 0 && natH > 0 && video.currentTime !== lastVideoTime) {
              lastVideoTime = video.currentTime;

              if (canvasRef.current.width !== natW || canvasRef.current.height !== natH) {
                canvasRef.current.width = natW;
                canvasRef.current.height = natH;
              }

              const timestamp = Math.max(Math.floor(performance.now()), lastDetectTimestampRef.current + 1);
              lastDetectTimestampRef.current = timestamp;

              const detections = faceDetectorRef.current.detectForVideo(video, timestamp);
              const ctx = canvasRef.current.getContext("2d");
              ctx.clearRect(0, 0, natW, natH);

              const hasFace = Boolean(detections && detections.detections && detections.detections.length > 0);
              if (hasFace !== lastFaceDetectedRef.current) {
                lastFaceDetectedRef.current = hasFace;
                setIsFaceDetected(hasFace);
              }

              if (!hasFace) {
                ctx.font = "13px monospace";
                ctx.fillStyle = "#D97757";
                ctx.fillText("no face detected", 12, 24);
              } else {
                const bbox = detections.detections[0].boundingBox;

                // Flip X to account for the CSS scaleX(-1) on the video element.
                const flippedX = natW - bbox.originX - bbox.width;

                ctx.strokeStyle = "#9FE870";
                ctx.lineWidth = 3;
                ctx.strokeRect(flippedX, bbox.originY, bbox.width, bbox.height);
              }
            }
          }
        } catch (err) {
          console.warn("Live face detection frame skipped:", err);
        }
        requestRef.current = requestAnimationFrame(renderLoop);
      };

      // Start the fast loop
      requestRef.current = requestAnimationFrame(renderLoop);

      // --- THE SLOW LOOP (1.5 Seconds): Python CNN Inference ---
      liveIntervalRef.current = setInterval(() => {
        if (webcamRef.current && !isLiveRequestInFlightRef.current) {
          const imageSrc = webcamRef.current.getScreenshot();
          if (imageSrc) {
            performLiveAnalysis(imageSrc);
          }
        }
      }, 1500);

    } else {
      // Stop all loops if Live Mode is turned off
      if (liveIntervalRef.current) clearInterval(liveIntervalRef.current);
      if (requestRef.current) cancelAnimationFrame(requestRef.current);
      lastLiveErrorAtRef.current = 0;
      lastFaceDetectedRef.current = false;
      setIsFaceDetected(false);
      // Clear the canvas
      if (canvasRef.current) {
        const ctx = canvasRef.current.getContext("2d");
        ctx.clearRect(0, 0, canvasRef.current.width, canvasRef.current.height);
      }
    }

    return () => {
      if (liveIntervalRef.current) clearInterval(liveIntervalRef.current);
      if (requestRef.current) cancelAnimationFrame(requestRef.current);
    }
  }, [isLiveMode, performLiveAnalysis]);

  const handleToggleCamera = () => {
    const newActiveState = !isWebcamActive;
    abortActiveRequest();
    if (objectUrlRef.current) {
      URL.revokeObjectURL(objectUrlRef.current);
      objectUrlRef.current = null;
    }
    setImagePreview(null);
    setSelectedFile(null);
    setResults(null);
    setShowAllAttributes(false);
    setIsWebcamActive(newActiveState);
    setIsLiveMode(newActiveState);
  };

  const handleWebcamError = useCallback(() => {
    abortActiveRequest();
    setIsLiveMode(false);
    setIsWebcamActive(false);
    setResults({ error: "Camera access denied or no webcam found. Check browser permissions." });
  }, [abortActiveRequest]);

  return (
    <div className="flex flex-col items-center p-10 font-sans">
      {/* Main Header */}
      <div className="text-center mb-10">
        <h1 className="text-3xl font-semibold text-white mb-2">AI face attribute analyzer</h1>
        <p className="text-gray-400 font-mono text-sm">Detects 40 facial attributes via on-device crop + CNN inference</p>
      </div>

      {/* Upload Controls Panel */}
      <div className="bg-[#11120F] p-4 sm:p-6 rounded-xl border border-[#2A2B27] flex flex-wrap gap-4 justify-between items-center mb-8 w-full max-w-5xl shadow-2xl">
        <div className="flex flex-wrap gap-3">
          <label className="bg-theme-lime text-[#11120F] hover:bg-[#8ade5e] px-5 py-2.5 rounded-md cursor-pointer transition font-semibold flex items-center space-x-2 text-sm">
            <Upload size={18} />
            <span>Upload image</span>
            <input type="file" className="hidden" accept="image/*" onChange={handleImageUpload} />
          </label>
          <button
            onClick={handleToggleCamera}
            className={`px-5 py-2.5 rounded-md transition font-semibold flex items-center space-x-2 text-sm ${isWebcamActive ? 'bg-[#2A2B27] text-white border border-[#444] hover:bg-[#333]' : 'bg-transparent border border-theme-secondaryBorder text-gray-200 hover:text-white hover:bg-[#2A2B27]'}`}
          >
            <Camera size={18} />
            <span>{isWebcamActive ? "Close camera" : "Open camera"}</span>
          </button>

          {/* Snap Photo feature when camera is open */}
          {isWebcamActive && (
            <button onClick={capturePhoto} className="bg-white text-black hover:bg-gray-200 px-5 py-2.5 rounded-md transition font-semibold flex items-center space-x-2 text-sm">
              <Camera size={18} />
              <span>Snap photo</span>
            </button>
          )}
        </div>
        <div className="text-gray-500 font-mono text-xs">
          jpg • png • webcam
        </div>
      </div>

      <div className="flex flex-col lg:flex-row gap-6 w-full max-w-5xl justify-center items-stretch lg:h-[480px]">

        {/* Left Side: Camera / Image Box */}
        <div className="flex flex-col items-center w-full lg:w-1/2 min-h-[360px] lg:h-full">

          {isWebcamActive && (
            <div className="flex flex-col items-center bg-[#11120F] border border-[#2A2B27] rounded-xl overflow-hidden shadow-2xl relative w-full h-full">

              {/* Floating Status Text OVER the webcam */}
              <div className={`absolute top-4 left-4 z-20 flex items-center space-x-2 font-mono text-xs font-semibold ${isFaceDetected ? 'text-theme-lime' : 'text-theme-rust'}`}>
                <div className={`w-1.5 h-1.5 rounded-full animate-pulse ${isFaceDetected ? 'bg-theme-lime' : 'bg-theme-rust'}`}></div>
                <span>{isFaceDetected ? "face detected" : "scanning for face..."}</span>
              </div>
              <div className="absolute top-4 right-4 z-20 text-theme-lime font-mono text-xs font-semibold">
                crop +35%/+25%
              </div>

              <div className="relative flex-grow w-full flex items-center justify-center bg-black overflow-hidden min-h-0">
                {/* The inner div perfectly hugs the video's natural aspect ratio */}
                <div className="relative w-full">
                  <Webcam
                    audio={false}
                    ref={webcamRef}
                    screenshotFormat="image/jpeg"
                    onUserMediaError={handleWebcamError}
                    style={{ transform: 'scaleX(-1)' }}
                    className="block w-full h-auto opacity-80"
                    videoConstraints={{ facingMode: "user" }}
                  />
                  <canvas
                    ref={canvasRef}
                    className="absolute top-0 left-0 z-10 w-full h-full pointer-events-none"
                  />
                </div>
              </div>

              {/* Bottom Info Strip */}
              <div className="w-full bg-[#0A0B09] px-4 py-3 border-t border-[#2A2B27] flex justify-between items-center flex-shrink-0">
                <span className="text-gray-500 font-mono text-xs">
                  {results && results.inference_time
                    ? `inference ${results.inference_time} • 160x160 tensor`
                    : "awaiting inference • 160x160 tensor"}
                </span>
              </div>
            </div>
          )}
          {imagePreview && !isWebcamActive && (
            <div className="flex flex-col items-center justify-between bg-[#11120F] border border-[#2A2B27] rounded-xl overflow-hidden shadow-2xl w-full h-full p-4 gap-3">
              {/* inline-block wrapper shrink-fits to the rendered image's exact dimensions */}
              <div className="flex-grow w-full flex items-center justify-center min-h-0">
                <div className="relative inline-block rounded-lg">
                  <img
                    src={imagePreview}
                    alt="Target face"
                    className="max-h-[370px] w-auto max-w-full block rounded-lg"
                  />

                  {/* Draw the bounding box if the backend found a face */}
                  {results && results.box && (
                    <div
                      className="absolute border-2 border-theme-lime rounded-[12px] shadow-[0_0_15px_rgba(159,232,112,0.3)] transition-all duration-300 pointer-events-none"
                      style={{
                        left: `${(results.box.x / results.box.original_w) * 100}%`,
                        top: `${(results.box.y / results.box.original_h) * 100}%`,
                        width: `${(results.box.w / results.box.original_w) * 100}%`,
                        height: `${(results.box.h / results.box.original_h) * 100}%`,
                      }}
                    >
                      <span className="absolute top-1.5 left-1.5 bg-[#0A0B09]/85 rounded text-theme-lime font-mono text-xs whitespace-nowrap px-1.5 py-0.5 font-semibold">
                        • face detected
                      </span>
                    </div>
                  )}
                </div>
              </div>
              <div className="flex-shrink-0 flex space-x-2">
                <button onClick={handleAnalyze} disabled={isAnalyzing} className={`px-6 py-2 rounded-md font-semibold text-sm transition ${isAnalyzing ? 'bg-[#2A2B27] text-gray-400 cursor-not-allowed' : 'bg-white text-black hover:bg-gray-200'}`}>
                  {isAnalyzing ? "Analyzing..." : "Analyze Face"}
                </button>
              </div>
            </div>
          )}
          {!imagePreview && !isWebcamActive && (
            <div className="flex flex-col items-center justify-center bg-[#11120F] border border-dashed border-[#2A2B27] rounded-xl w-full h-full p-6 text-center">
              <p className="text-gray-500 font-mono text-sm">no image or camera active</p>
              <p className="text-gray-600 font-mono text-xs mt-2">
                upload a photo or open camera to start scanning
              </p>
            </div>
          )}
        </div>

        {/* Right Side: Results Panel */}
        <div className="w-full lg:w-1/2 min-h-[360px] lg:h-full">
          {results ? (
            results.error ? (
              <div className="bg-[#11120F] p-6 rounded-xl shadow-2xl w-full border border-theme-rust h-full flex flex-col justify-center items-center text-center px-10">
                <div className="w-3 h-3 rounded-full bg-theme-rust animate-pulse mb-4"></div>
                <p className="text-theme-rust font-mono text-sm">{results.error}</p>
                {results.error.toLowerCase().includes("face") && !isWebcamActive && (
                  <p className="text-gray-500 font-mono text-xs mt-2">Try uploading an image with a clearer face.</p>
                )}
              </div>
            ) : (
              <div className="bg-[#11120F] p-6 rounded-xl shadow-2xl w-full border border-[#2A2B27] h-full flex flex-col">
                <div className="pb-4 border-b border-[#2A2B27] mb-6 flex flex-row justify-between items-end flex-shrink-0">
                  <h2 className="text-lg font-semibold text-white">Attributes</h2>
                  <p className="text-theme-lime font-mono text-xs mt-1">backend {results.inference_time}</p>
                </div>

                <div className="space-y-4 flex-grow overflow-y-auto custom-scrollbar pr-2">
                  {results.results
                    .slice(0, showAllAttributes ? results.results.length : 5)
                    .sort((a, b) => a.name === 'Blurry' ? 1 : b.name === 'Blurry' ? -1 : 0)
                    .map((attribute) => {
                      const isBlurry = attribute.name === 'Blurry';
                      let barColor = 'bg-theme-lime';
                      let textColor = 'text-theme-lime';

                      if (isBlurry || attribute.confidence < 40.0) {
                        barColor = 'bg-theme-rust';
                        textColor = 'text-theme-rust';
                      } else if (attribute.confidence < 80.0) {
                        barColor = 'bg-theme-olive';
                        textColor = 'text-theme-olive';
                      }

                      return (
                        <div key={attribute.name} className={`flex flex-col mb-5 ${isBlurry ? 'opacity-80' : ''}`}>
                          <div className="flex justify-between mb-1 text-sm tracking-wide">
                            <span className="text-gray-400 font-normal">{attribute.name}</span>
                            <span className={`${textColor} font-mono font-medium`}>{attribute.confidence}%</span>
                          </div>
                          <div className={`w-full h-1 rounded-full ${isBlurry ? 'bg-[#3D2520]' : 'bg-[#1C2018]'}`}>
                            <div
                              className={`${barColor} h-1 transition-all duration-700 rounded-full`}
                              style={{ width: `${attribute.confidence}%` }}
                            ></div>
                          </div>
                        </div>
                      );
                    })}

                  {!showAllAttributes && results.results.length === 0 && (
                    <p className="text-center text-gray-400 italic mt-10">No attributes detected.</p>
                  )}
                </div>

                {/* NEW: Pinned toggle button at the bottom */}
                <div className="pt-4 border-t border-[#2A2B27] mt-4 flex justify-center flex-shrink-0">
                  <button
                    onClick={() => setShowAllAttributes(!showAllAttributes)}
                    className="py-1.5 px-4 bg-transparent border border-[#2A2B27] hover:bg-[#2A2B27] rounded-md text-xs font-semibold transition text-gray-400 flex items-center space-x-1"
                  >
                    <span>{showAllAttributes ? "Show top 5" : "Show all 40"}</span>
                    <ArrowDown size={14} className={showAllAttributes ? "rotate-180 transition" : "transition"} />
                  </button>
                </div>
              </div>
            )
          ) : (
            <div className="bg-[#11120F] p-6 rounded-xl shadow-2xl w-full border border-[#2A2B27] h-full flex flex-col justify-center items-center">
              <p className="text-gray-500 font-mono text-sm">awaiting feed...</p>
              <p className="text-gray-600 font-mono text-xs mt-2">
                first request may take ~30s if backend is waking up
              </p>
            </div>
          )}
        </div>
      </div>

      <div className="w-full max-w-5xl mt-6 border-t border-[#2A2B27] pt-4">
        <p className="text-gray-500 font-mono text-xs">
          images processed in-memory, never stored
        </p>
      </div>

    </div>
  )
}

export default Home;
