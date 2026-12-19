/** Material Symbols Outlined, as used throughout the Stitch screens. */
export default function Icon({ name, size, className = "", style, filled = false, ...rest }) {
  return (
    <span
      className={`material-symbols-outlined ${className}`}
      style={{
        ...(size ? { fontSize: size } : null),
        ...(filled ? { fontVariationSettings: '"FILL" 1, "wght" 400, "GRAD" 0, "opsz" 24' } : null),
        ...style,
      }}
      aria-hidden="true"
      {...rest}
    >
      {name}
    </span>
  );
}
