import { useState, useRef, useEffect } from "react";
import { Video, Pause, Play, Square, Loader2 } from "lucide-react";

export default function TextToSign() {
  const [inputText, setInputText] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [isPlaying, setIsPlaying] = useState(false);
  const [error, setError] = useState("");
  const [currentVideoUrl, setCurrentVideoUrl] = useState("");
  const [wordVideoMap, setWordVideoMap] = useState<Record<string, string>>({});
  const [availableWords, setAvailableWords] = useState<string[]>([]);

  const videoRef = useRef<HTMLVideoElement | null>(null);

  // ========================================
  // labels.txt 단어-동영상 매핑 로드(CRLF 완전 제거)
  // ========================================
  useEffect(() => {
    const loadLabels = async () => {
      try {
        const response = await fetch("/labels.txt");

        if (!response.ok) {
          console.warn("⚠️ labels.txt 로드 실패");
          return;
        }

        let text = await response.text();

        // Windows CRLF(\r\n) 문제 해결 — \r 제거
        text = text.replace(/\r/g, "");

        const lines = text
          .split("\n")
          .map((line) => line.trim())
          .filter((line) => line.length > 0);

        const mapping: Record<string, string> = {};
        const wordSet = new Set<string>();

        lines.forEach((line) => {
          const parts = line.split(/\s+/);

          if (parts.length >= 2) {
            const filename = parts[0].trim();
            const word = parts.slice(1).join(" ").trim();

            if (!mapping[word]) {
              mapping[word] = `/F_only/${filename}.mp4`;
              wordSet.add(word);
            }
          }
        });

        setWordVideoMap(mapping);
        setAvailableWords(Array.from(wordSet).sort());

        console.log(`✅ ${wordSet.size}개의 단어 매핑 로드 완료`);
      } catch (err) {
        console.warn("⚠️ labels.txt 파일 읽기 오류:", err);
      }
    };

    loadLabels();
  }, []);

  // ========================================
  // 동영상 재생 처리
  // ========================================
  const handleGenerateSign = async () => {
    if (!inputText.trim() || isLoading) return;

    setIsLoading(true);
    setError("");
    setIsPlaying(false);

    try {
      const word = inputText.trim();
      const videoUrl = wordVideoMap[word];

      if (videoUrl) {
        console.log(`🔍 단어 찾음: ${word}`);
        console.log(`🎬 동영상 URL: ${videoUrl}`);

        setCurrentVideoUrl(videoUrl);
        setIsLoading(false);

        setTimeout(() => {
          if (videoRef.current) {
            videoRef.current
              .play()
              .then(() => setIsPlaying(true))
              .catch((err) => {
                console.error("❌ 재생 오류:", err);
                setError(
                  "동영상을 재생할 수 없습니다.\n파일 형식 또는 경로를 확인하세요."
                );
              });
          }
        }, 120);
      } else {
        throw new Error(`"${word}" 단어에 해당하는 수어 영상이 없습니다.`);
      }
    } catch (err: unknown) {
      console.error("❌ 매핑 오류:", err);
      setError(err instanceof Error ? err.message : "수어 영상을 찾지 못했습니다.");
      setIsLoading(false);
    }
  };

  // ========================================
  // 재생/정지/정지 기능
  // ========================================
  const handlePlayPause = () => {
    if (!videoRef.current) return;

    if (isPlaying) {
      videoRef.current.pause();
      setIsPlaying(false);
    } else {
      videoRef.current.play();
      setIsPlaying(true);
    }
  };

  const handleStop = () => {
    if (!videoRef.current) return;

    videoRef.current.pause();
    videoRef.current.currentTime = 0;
    setIsPlaying(false);
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-blue-50 to-indigo-100 p-8">
      <div className="max-w-4xl mx-auto space-y-6">
        {/* 헤더 */}
        <div className="text-center mb-8">
          <h1 className="text-4xl font-bold text-slate-800 mb-2">
            수어 번역기
          </h1>
          <p className="text-slate-600">
            단어를 입력하면 수어 동영상으로 변환합니다
          </p>
        </div>

        {/* 동영상 플레이어 */}
        <div className="bg-white rounded-3xl shadow-2xl p-8">
          <div className="relative bg-gradient-to-br from-slate-800 to-slate-900 rounded-2xl overflow-hidden aspect-video">
            {!currentVideoUrl && !isLoading && (
              <div className="absolute inset-0 flex items-center justify-center">
                <Video className="w-20 h-20 text-slate-600 mx-auto mb-4" />
              </div>
            )}

            {currentVideoUrl && (
              <video
                ref={videoRef}
                src={currentVideoUrl}
                className="w-full h-full object-cover scale-125"
                onEnded={() => setIsPlaying(false)}
                onError={() =>
                  setError(
                    "동영상 파일을 불러올 수 없습니다.\n경로나 파일명을 확인하세요."
                  )
                }
              />
            )}

            {isLoading && (
              <div className="absolute inset-0 bg-black/70 flex items-center justify-center">
                <Loader2 className="w-12 h-12 text-white animate-spin mx-auto mb-4" />
                <p className="text-white text-lg">수어 동영상 로딩 중...</p>
              </div>
            )}

            {error && (
              <div className="absolute inset-0 bg-black/70 flex items-center justify-center p-8">
                <div className="text-center">
                  <p className="text-red-400 text-lg mb-4 whitespace-pre-line">
                    {error}
                  </p>
                  <button
                    onClick={() => setError("")}
                    className="px-6 py-2 bg-white/20 hover:bg-white/30 text-white rounded-lg"
                  >
                    닫기
                  </button>
                </div>
              </div>
            )}
          </div>

          {/* 동영상 컨트롤 */}
          <div className="mt-6 flex items-center justify-center gap-4">
            <button
              onClick={handlePlayPause}
              disabled={!currentVideoUrl}
              className="p-4 bg-blue-600 hover:bg-blue-700 disabled:bg-slate-300 text-white rounded-full"
            >
              {isPlaying ? (
                <Pause className="w-8 h-8" />
              ) : (
                <Play className="w-8 h-8" />
              )}
            </button>

            <button
              onClick={handleStop}
              disabled={!currentVideoUrl}
              className="p-4 bg-red-600 hover:bg-red-700 disabled:bg-slate-300 text-white rounded-full"
            >
              <Square className="w-8 h-8" />
            </button>
          </div>
        </div>

        {/* 단어 입력 */}
        <div className="bg-white rounded-3xl shadow-2xl p-8">
          <div className="relative">
            <input
              type="text"
              placeholder="단어를 입력하세요..."
              value={inputText}
              onChange={(e) => setInputText(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && handleGenerateSign()}
              className="w-full text-xl px-6 py-4 pr-28 border-2 border-slate-200 rounded-2xl"
            />
            <button
              onClick={handleGenerateSign}
              disabled={!inputText.trim()}
              className="absolute right-2 top-1/2 -translate-y-1/2 px-6 py-2 bg-blue-600 text-white rounded-xl"
            >
              입력
            </button>
          </div>

          <div className="pt-4 border-t border-slate-200 mt-4">
            <p className="text-sm text-slate-600 mb-3 font-semibold">
              등록된 단어 ({availableWords.length}개):
            </p>

            <div className="flex flex-wrap gap-2 max-h-60 overflow-y-auto p-2 bg-slate-50 rounded-lg">
              {availableWords.map((word, idx) => (
                <button
                  key={idx}
                  onClick={() => setInputText(word)}
                  className="px-3 py-1.5 bg-white hover:bg-blue-100 border rounded-lg text-sm"
                >
                  {word}
                </button>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
