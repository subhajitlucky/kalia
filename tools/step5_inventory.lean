open tactic

meta def entry (e : environment) : declaration → list string → list string
| (declaration.thm n _ _ _) xs :=
  match e.decl_olean n, e.decl_pos n with
  | some path, some p := (path ++ "|" ++ to_string p.line ++ "|" ++ to_string p.column ++ "|" ++ to_string n) :: xs
  | _, _ := xs
  end
| (declaration.ax n _ _) xs := ("AXIOM|" ++ to_string n) :: xs
| _ xs := xs

run_cmd do
  e ← get_env,
  trace ("TRUST|" ++ to_string e.trust_lvl),
  let rows := e.fold ([] : list string) (entry e),
  rows.mmap' (λ s, trace s)
