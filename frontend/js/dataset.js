fetch('/api/dataset-info').then(r=>r.json()).then(d=>{
 document.getElementById('datasetInfo').innerHTML =
 `<p><b>${d.filename}</b> · ${d.rows} rows · ${d.columns} columns</p>
 <p><b>Prediction features:</b> ${d.prediction_features.join(', ')}</p>
 <h3>Feature ranges</h3><ul>${Object.entries(d.feature_ranges).map(([k,v])=>`<li>${k}: ${v.min.toFixed(3)} to ${v.max.toFixed(3)}</li>`).join('')}</ul>`;
 const rows=d.preview;
 const cols=Object.keys(rows[0]||{});
 document.getElementById('preview').innerHTML='<table><thead><tr>'+cols.map(c=>`<th>${c}</th>`).join('')+'</tr></thead><tbody>'+
 rows.map(r=>'<tr>'+cols.map(c=>`<td>${r[c]??''}</td>`).join('')+'</tr>').join('')+'</tbody></table>';
}).catch(e=>document.getElementById('datasetInfo').innerHTML='<div class="notice error">Could not load dataset information.</div>');