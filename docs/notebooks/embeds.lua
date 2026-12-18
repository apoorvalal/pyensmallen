-- Strip local paths from Quarto's metadata. The likelihood excerpts compare
-- interfaces. Their old, unpaired stopwatch outputs belong to the originals.
function Div(block)
  if not block.classes:includes("quarto-embed-nb-cell") then return end
  local source = block.attributes.notebook or ""
  block.attributes.notebook = nil
  if source:match("likelihood_comparison") then
    return block:walk({
      Div = function(child)
        if child.classes:includes("cell-output") then return {} end
      end
    })
  end
  return block
end
