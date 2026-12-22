export function NexusBotHero() {
  return (
    <div className="nexus-bot-stage" aria-label="NEXUS AI Assistant">
      <div className="nexus-bot-glow" />
      <div className="nexus-bot-orbit">
        <span className="nexus-bot-node" />
      </div>

      <div className="nexus-bot-float">
        <svg
          className="nexus-bot-svg"
          viewBox="0 0 120 120"
          fill="none"
          xmlns="http://www.w3.org/2000/svg"
          role="img"
          aria-hidden="true"
        >
          <defs>
            <linearGradient id="nbHeadFill" x1="24" y1="28" x2="96" y2="92" gradientUnits="userSpaceOnUse">
              <stop offset="0%" stopColor="#2e264d" />
              <stop offset="55%" stopColor="#161829" />
              <stop offset="100%" stopColor="#0d0f1a" />
            </linearGradient>
            <linearGradient id="nbStroke" x1="20" y1="28" x2="100" y2="92" gradientUnits="userSpaceOnUse">
              <stop offset="0%" stopColor="#c4b5fd" stopOpacity="0.9" />
              <stop offset="50%" stopColor="#8b5cf6" stopOpacity="0.55" />
              <stop offset="100%" stopColor="#38bdf8" stopOpacity="0.85" />
            </linearGradient>
            <linearGradient id="nbEyeGlow" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#7dd3fc" />
              <stop offset="100%" stopColor="#a78bfa" />
            </linearGradient>
            <filter id="nbNeon" x="-40%" y="-40%" width="180%" height="180%">
              <feGaussianBlur stdDeviation="2.4" result="blur" />
              <feMerge>
                <feMergeNode in="blur" />
                <feMergeNode in="SourceGraphic" />
              </feMerge>
            </filter>
          </defs>

          <line x1="60" y1="30" x2="60" y2="17" stroke="#9b7bff" strokeWidth="2.5" strokeLinecap="round" />
          <circle className="bot-antenna-tip" cx="60" cy="14" r="4.2" fill="#38bdf8" filter="url(#nbNeon)" />

          <rect x="16" y="50" width="9" height="22" rx="4.5" fill="#1b1d30" stroke="url(#nbStroke)" strokeWidth="1.6" />
          <rect x="95" y="50" width="9" height="22" rx="4.5" fill="#1b1d30" stroke="url(#nbStroke)" strokeWidth="1.6" />

          <rect
            x="24"
            y="30"
            width="72"
            height="58"
            rx="25"
            fill="url(#nbHeadFill)"
            stroke="url(#nbStroke)"
            strokeWidth="2"
          />

          <path d="M40 36 Q60 32 80 36" stroke="#ffffff" strokeOpacity="0.22" strokeWidth="2" strokeLinecap="round" />

          <rect
            x="33"
            y="42"
            width="54"
            height="33"
            rx="14"
            fill="#070812"
            stroke="#8b5cf6"
            strokeOpacity="0.4"
            strokeWidth="1.2"
          />

          <rect className="bot-eye" x="44" y="51" width="9" height="13" rx="4.5" fill="url(#nbEyeGlow)" filter="url(#nbNeon)" />
          <rect className="bot-eye" x="67" y="51" width="9" height="13" rx="4.5" fill="url(#nbEyeGlow)" filter="url(#nbNeon)" />

          <path d="M54 68.5 Q60 72 66 68.5" stroke="#7dd3fc" strokeOpacity="0.8" strokeWidth="1.8" strokeLinecap="round" />

          <ellipse className="bot-thruster" cx="60" cy="96" rx="15" ry="3" fill="#8b5cf6" fillOpacity="0.45" filter="url(#nbNeon)" />
        </svg>
      </div>

      <div className="nexus-bot-shadow" />
    </div>
  );
}