/* Consumer UI: saved defaults, category prompts and evidence-preserving refinements. */
(()=>{
  const $=id=>document.getElementById(id);
  const experiences={
    shopping:{placeholder:'What are you thinking of buying?',examples:[['Find my next headphones','Noise-cancelling headphones under $300 for long workdays'],['Make my desk more comfortable','Help me choose an office chair under $400 for a small workspace']],chips:['Lower the price','Prioritize comfort','Explain the upgrade']},
    travel:{placeholder:'What kind of escape are you looking for?',examples:[['A weekend away','Help me pick a relaxing destination for a three-day weekend'],['Something different','Where should we go for a week of food, walking and exploring?']],chips:['Less travel time','Lower the total budget','A slower pace']},
    dining:{placeholder:'What sounds good, and where?',examples:[['A dinner worth going out for','Find somewhere for a relaxed date-night dinner'],['Bring everyone together','Help me find a restaurant for dinner with friends, including a vegetarian']],chips:['Somewhere quieter','Less expensive','More adventurous food']},
    general:{placeholder:'What has you curious?',examples:[['Understand the big picture','How did humans evolve from single-celled organisms?'],['Help me figure it out','How can I choose a new hobby I will actually stick with?']],chips:['Make it simpler','Give me an example','Go deeper']}
  };
  window.consumerCategory='shopping';
  let active=null;
  async function api(url,body){const response=await fetch(url,{method:body?'POST':'GET',headers:{'Content-Type':'application/json'},...(body?{body:JSON.stringify(body)}:{})});const data=await response.json();if(!response.ok)throw Error(data.error||'Could not save this change.');return data;}
  function category(value){window.consumerCategory=value;const c=experiences[value];$('query').placeholder=c.placeholder;document.querySelectorAll('[data-category]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.category===value)));$('suggestions').replaceChildren(...c.examples.map(([title,query])=>{const button=document.createElement('button');button.className='suggestion';button.type='button';const strong=document.createElement('strong'),span=document.createElement('span');strong.textContent=title;span.textContent=query;button.append(strong,span);button.onclick=()=>{$('query').value=query;$('query').focus();};return button;}));}
  document.querySelectorAll('[data-category]').forEach(b=>b.onclick=()=>category(b.dataset.category));
  category('shopping');
  const fields={location:'prefLocation',shopping:'prefShopping',travel:'prefTravel',dining:'prefDining'};
  function fill(p){Object.entries(fields).forEach(([key,id])=>$(id).value=p[key]||'');}
  api('/api/preferences').then(data=>fill(data.preferences)).catch(e=>$('preferencesStatus').textContent=e.message);
  $('preferencesForm').onsubmit=async e=>{e.preventDefault();try{const preferences=Object.fromEntries(Object.entries(fields).map(([key,id])=>[key,$(id).value]));await api('/api/preferences',{preferences});$('preferencesStatus').textContent='Saved. You can edit or forget these at any time.';}catch(e){$('preferencesStatus').textContent=e.message;}};
  $('clearPreferences').onclick=async()=>{try{await api('/api/preferences',{preferences:{}});fill({});$('preferencesStatus').textContent='Your saved preferences have been forgotten.';}catch(e){$('preferencesStatus').textContent=e.message;}};
  window.addEventListener('decision-status',({detail})=>{
    active=detail;
    const ready=detail.state==='complete';
    $('refineForm').querySelector('button').disabled=!ready;
    $('refineStatus').textContent=ready?'': 'Refinement is available when this decision finishes.';
    $('refineChips').replaceChildren(...(experiences[detail.category||'general']||experiences.general).chips.map(label=>{const b=document.createElement('button');b.type='button';b.className='choice';b.textContent=label;b.disabled=!ready;b.onclick=()=>{$('refineText').value=label;$('refineText').focus();};return b;}));
    $('feedbackText').value=detail.feedback||'';
    $('feedbackStatus').textContent='';
  });
  $('refineForm').onsubmit=async e=>{e.preventDefault();if(!active||active.state!=='complete')return;const button=e.submitter;button.disabled=true;try{const result=await api('/api/runs/'+active.runId+'/refine',{instruction:$('refineText').value});$('refineText').value='';window.continueDecision(result);}catch(e){$('refineStatus').textContent=e.message;}finally{button.disabled=false;}};
  $('feedbackForm').onsubmit=async e=>{e.preventDefault();if(!active)return;try{await api('/api/runs/'+active.runId+'/feedback',{feedback:$('feedbackText').value});$('feedbackStatus').textContent='Saved with this decision. Update your preferences above to apply it to future requests.';}catch(e){$('feedbackStatus').textContent=e.message;}};
  $('newResearch').textContent='+ New decision';
  document.querySelector('.history-head strong').textContent='Your decisions';
  // Make the research trail visible while it is happening — short, but never mysterious.
  const progress=$('progress');const progressPanel=document.createElement('section');progressPanel.className='progress-details';progressPanel.setAttribute('aria-live','polite');
  const progressSummary=document.createElement('div');progressSummary.className='progress-summary';progressSummary.textContent='Preparing your research';progress.before(progressPanel);progressPanel.append(progressSummary,progress);
  window.addEventListener('decision-status',({detail})=>{const labels={plan:'Deciding what will matter',research:'Looking for real options and evidence',review:'Checking the research holds up',checkpoint:'Waiting for your decision',followup:'Checking the remaining gaps',currency:'Verifying what is current',write:'Turning it into a clear recommendation',editorial_review:'Giving the recommendation a final review'};progressSummary.textContent=detail.state==='complete'?'Research complete — your decision is ready':detail.state==='failed'?'Research stopped':labels[detail.stage]||'Preparing your research';progressPanel.dataset.state=detail.state;});
  progressPanel.hidden=progress.hidden;
  new MutationObserver(()=>{progressPanel.hidden=progress.hidden;}).observe(progress,{attributes:true,attributeFilter:['hidden']});
})();
