/** @type {import('tailwindcss').Config} */
module.exports = {
  content: [
    "./app/**/*.{js,ts,jsx,tsx,mdx}",
    "./components/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  theme: {
    extend: {
      fontFamily: {
        mono: ["'Space Mono'", "monospace"],
        display: ["'Syne'", "sans-serif"],
        body: ["'DM Sans'", "sans-serif"],
      },
      colors: {
        earth: {
          400: "#5aaa48",
          500: "#3a8d2c",
          600: "#266e18",
          700: "#1a5510",
          800: "#103a0a",
          900: "#0a2506",
        },
        sand: {
          200: "#e8d9b8",
          300: "#d4bc87",
        },
        void: "#0c1210",
        terminal: "#141f1a",
        scan: "#39ff14",
      },
    },
  },
  plugins: [],
};