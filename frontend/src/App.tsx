import { useState } from "react";
import { Camera, Type } from "lucide-react";
import SignToText from "./SignToText";
import TextToSign from "./TextToSign";

export default function SignLanguageTranslator() {
  const [mode, setMode] = useState<"signToText" | "textToSign">("signToText");

  const toggleMode = () => {
    setMode((prev) => (prev === "signToText" ? "textToSign" : "signToText"));
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-50 to-slate-100">
      {/* 상단 헤더 */}
      <header className="flex items-center justify-between px-8 py-6">
        <div className="text-3xl font-bold text-slate-800">9012</div>
        <button
          onClick={toggleMode}
          className="flex items-center gap-2 px-6 py-3 bg-white rounded-xl shadow-sm hover:shadow-md transition-shadow text-slate-700 font-medium"
        >
          {mode === "signToText" ? (
            <>
              <Camera className="w-5 h-5" />
              수어 → 텍스트
            </>
          ) : (
            <>
              <Type className="w-5 h-5" />
              텍스트 → 수어
            </>
          )}
        </button>
      </header>

      {/* 메인 콘텐츠 */}
      <main className="flex items-center justify-center px-8 py-12">
        <div className="w-full max-w-4xl">
          {mode === "signToText" ? <SignToText /> : <TextToSign />}
        </div>
      </main>
    </div>
  );
}
