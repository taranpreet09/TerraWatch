/** @type {import('tailwindcss').Config} */
module.exports = {
  content: [
    "./app/**/*.{js,ts,jsx,tsx,mdx}",
    "./components/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  theme: {
    extend: {
      fontFamily: {
        mono:    ["'IBM Plex Mono'", "monospace"],
        display: ["'Cabinet Grotesk'", "sans-serif"],
        body:    ["'Lora'", "Georgia", "serif"],
      },
      colors: {
        // Backgrounds
        base:    "#f4f6f3",
        surface: "#ffffff",
        panel:   "#f8faf7",
        header:  "#1c2b1e",

        // Borders
        border: {
          DEFAULT: "#dde5db",
          strong:  "#b8c9b4",
        },

        // Text
        text: {
          primary:   "#1a2e1c",
          secondary: "#4a6250",
          muted:     "#7a9480",
          inverse:   "#e8f0e6",
        },

        // Accent
        accent: {
          DEFAULT: "#2d7a3a",
          light:   "#e8f5e9",
          glow:    "#4caf50",
        },

        // Keep legacy names so old component classes don't break
        earth: {
          400: "#4a6250",
          500: "#3a5240",
          600: "#2a4230",
          700: "#1e3224",
          800: "#152618",
          900: "#0e1a10",
        },
        sand: {
          200: "#e8f0e6",
          300: "#c8d8c4",
        },
        void:     "#f4f6f3",
        terminal: "#f8faf7",
        scan:     "#2d7a3a",
      },
      boxShadow: {
        card:   "0 1px 4px rgba(0,0,0,0.06), 0 4px 16px rgba(0,0,0,0.04)",
        panel:  "0 2px 8px rgba(0,0,0,0.06)",
        accent: "0 2px 12px rgba(45,122,58,0.25)",
      },
      borderRadius: {
        sm: "4px",
        md: "8px",
        lg: "12px",
      },
    },
  },
  plugins: [],
};