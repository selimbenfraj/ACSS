/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        ink: "#17233b",
        canvas: "#f5f7fb",
        brand: { 50: "#eef4ff", 100: "#dce8ff", 500: "#4675df", 600: "#315fc9", 700: "#244ba8" },
      },
      boxShadow: { card: "0 8px 28px rgba(22, 34, 59, 0.055)" },
      fontFamily: { sans: ["Inter", "ui-sans-serif", "system-ui", "sans-serif"] },
    },
  },
  plugins: [],
};
