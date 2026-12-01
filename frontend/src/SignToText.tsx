import { useState, useRef, useEffect, useCallback } from "react";
import { Camera, RotateCcw } from "lucide-react";

export default function SignToText() {
  const [recognizedWords, setRecognizedWords] = useState<string[]>([]);
  const [translationResult, setTranslationResult] =
    useState("아직 인식된 수어가 없습니다.");

  const [showCamera, setShowCamera] = useState(false);
  const [cameraError, setCameraError] = useState("");

  // true = 중복 허용 모드 (숫자만 인식)
  // false = 중복 제거 모드 (한글 포함 모든 수어 정상 인식)
  const [allowDuplicates, setAllowDuplicates] = useState(true);

  const [minConfidence, setMinConfidence] = useState(0.5);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const intervalRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const lastSaveTimeRef = useRef<number>(0);

  const API_URL = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

  /* ------------------- 카메라 시작 ------------------- */
  const startCamera = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 1280, height: 720 },
      });

      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }

      streamRef.current = stream;
      setShowCamera(true);
      setCameraError("");
    } catch (err: unknown) {
      setCameraError(
        err instanceof Error ? err.message : "카메라를 시작할 수 없습니다."
      );
    }
  };

  const stopCamera = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
    }
    streamRef.current = null;
  };

  /* ------------------- 프레임 캡처 (원본 방향 유지) ------------------- */
  const captureFrame = useCallback(() => {
    if (!videoRef.current || !canvasRef.current) return null;

    const video = videoRef.current;
    const canvas = canvasRef.current;
    const ctx = canvas.getContext("2d");
    if (!ctx) return null;

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    // ★ 화면은 거울모드지만 인식에는 원본 그대로 사용
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

    return canvas.toDataURL("image/jpeg", 0.8);
  }, []);

  /* ------------------- 서버 요청 ------------------- */
  const sendFrameToServer = useCallback(async () => {
    const frame = captureFrame();
    if (!frame) return;

    try {
      const res = await fetch(`${API_URL}/recognize_sign`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ frame }),
      });

      const data = await res.json();
      const rawText = data.text;
      const text: string =
        typeof rawText === "string"
          ? rawText.trim()
          : String(rawText ?? "").trim();
      const confidence: number =
        typeof data.confidence === "number" ? data.confidence : 1;

      // 공통 필터 (한글/숫자 모두 confidence 적용)
      if (!text || text === "" || confidence < minConfidence) return;

      const now = Date.now();

      if (allowDuplicates) {
        // -----------------------------
        // 중복 허용 모드 = 숫자만 인식
        // -----------------------------
        if (!/^[0-9]$/.test(text)) return;

        // 1초에 한 번만 추가
        if (now - lastSaveTimeRef.current >= 1000) {
          setRecognizedWords((prev) => [...prev, text]);
          lastSaveTimeRef.current = now;
        }
      } else {
        // -----------------------------
        // 중복 제거 모드 = 숫자 + 한글 모두 인식
        //   (중복만 제거, 숫자 제한 없음)
        // -----------------------------
        setRecognizedWords((prev) => {
          if (prev.includes(text)) return prev;
          return [...prev, text];
        });
      }
    } catch (err) {
      console.log("프레임 전송 오류", err);
    }
  }, [API_URL, allowDuplicates, captureFrame, minConfidence]);

  /* ------------------- recognizedWords 변경 → 문장 갱신 ------------------- */
  useEffect(() => {
    if (recognizedWords.length === 0) {
      setTranslationResult("아직 인식된 수어가 없습니다.");
      return;
    }

    if (allowDuplicates) {
      // 중복 허용 모드 = 숫자만 나열
      setTranslationResult(recognizedWords.join(" "));
    } else {
      // 중복 제거 모드 = 한글 단어도 정상적으로 출력
      const unique = recognizedWords.filter(
        (w, i, arr) => arr.indexOf(w) === i
      );
      setTranslationResult(unique.join(" "));
    }
  }, [recognizedWords, allowDuplicates]);

  /* ------------------- 첫 진입 시 카메라만 시작 ------------------- */
  useEffect(() => {
    startCamera();

    return () => {
      // 언마운트 시 정리
      if (intervalRef.current) {
        clearInterval(intervalRef.current);
        intervalRef.current = null;
      }
      stopCamera();
    };
  }, []);

  /* ------------------- 인식 인터벌: 모드/threshold 변경 반영 ------------------- */
  useEffect(() => {
    // 이전 interval 제거
    if (intervalRef.current) {
      clearInterval(intervalRef.current);
      intervalRef.current = null;
    }

    // 현재 allowDuplicates / minConfidence 상태를 캡처한 interval 생성
    intervalRef.current = setInterval(() => {
      sendFrameToServer();
    }, 500);

    return () => {
      if (intervalRef.current) {
        clearInterval(intervalRef.current);
        intervalRef.current = null;
      }
    };
  }, [sendFrameToServer]);

  /* ------------------- 초기화 ------------------- */
  const resetRecognition = () => {
    setRecognizedWords([]);
    lastSaveTimeRef.current = 0;
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-blue-50 to-indigo-100 p-8">
      <div className="max-w-4xl mx-auto space-y-6">
        <div className="text-center mb-8">
          <h1 className="text-4xl font-bold text-slate-800 mb-2">
            수어 번역기
          </h1>
          <p className="text-slate-600">웹캠 수어를 실시간으로 분석합니다.</p>
        </div>

        {/* 중복 옵션 UI */}
        <div className="bg-white shadow-lg p-4 rounded-xl text-center">
          <p className="font-bold text-slate-700 mb-2">인식 모드</p>
          <button
            onClick={() => setAllowDuplicates((v) => !v)}
            className="mt-1 px-4 py-2 bg-slate-800 text-white rounded-lg"
          >
            {allowDuplicates ? "중복 허용" : "중복 제거"}
          </button>
        </div>

        {/* confidence 슬라이더 */}
        <div className="bg-white shadow-lg p-4 rounded-xl text-center">
          <p className="font-bold text-slate-700 mb-2">
            최소 Confidence : {minConfidence.toFixed(2)}
          </p>
          <input
            type="range"
            min="0"
            max="1"
            step="0.05"
            value={minConfidence}
            onChange={(e) => setMinConfidence(parseFloat(e.target.value))}
            className="w-full mt-2"
          />
        </div>

        {/* 카메라 */}
        <div className="bg-white rounded-3xl shadow-2xl p-8">
          <div className="relative bg-slate-900 rounded-2xl overflow-hidden aspect-video">
            {showCamera ? (
              <>
                {/* ★ 화면에서만 거울모드 적용 */}
                <video
                  ref={videoRef}
                  className="w-full h-full object-cover"
                  muted
                  playsInline
                  style={{ transform: "scaleX(-1)" }}
                />
                <canvas ref={canvasRef} style={{ display: "none" }} />
              </>
            ) : (
              <div className="absolute inset-0 flex flex-col items-center justify-center text-slate-300">
                <Camera className="w-20 h-20 mb-4" />
                <p>카메라 연결 중...</p>
              </div>
            )}
          </div>
          {cameraError && (
            <p className="mt-4 text-center text-red-600">
              카메라 오류: {cameraError}
            </p>
          )}
        </div>

        {/* 결과 */}
        <div className="bg-white rounded-3xl shadow-2xl p-8">
          <div className="flex justify-between items-center mb-4">
            <h2 className="text-xl font-bold text-slate-800">인식 결과</h2>

            <button
              onClick={resetRecognition}
              className="px-4 py-2 bg-red-500 text-white rounded-lg flex items-center gap-2"
            >
              <RotateCcw className="w-5 h-5" />
              초기화
            </button>
          </div>

          <p className="text-3xl text-center text-slate-800 py-6">
            {translationResult}
          </p>
        </div>
      </div>
    </div>
  );
}
