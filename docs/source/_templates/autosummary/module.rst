{% extends "!autosummary/module.rst" %}

{#- zea.beamform re-exports: listed per submodule on the package page, and documented
    under their zea.beamform.X name on the submodule pages (see ``public_api`` in conf.py). -#}
{%- set public = public_api.get(fullname) %}

{%- block functions %}
{%- if fullname == "zea.beamform" %}
{%- for mod, api in public_api.items() %}
   .. rubric:: :mod:`{{ mod }}`

   .. autosummary::
   {% for item in api.classes + api.functions %}
      {{ item }}
   {%- endfor %}
{% endfor %}
{%- elif public %}
{%- set internal = functions | reject("in", public.functions) | list %}
{%- if internal %}
   .. rubric:: {{ _('Functions') }}

   .. autosummary::
   {% for item in internal %}
      {{ item }}
   {%- endfor %}
   {% endif %}
{%- else %}
{{ super() }}
{%- endif %}
{%- endblock %}

{%- block classes %}
{%- if fullname == "zea.beamform" %}
{%- elif public %}
{%- set internal = classes | reject("in", public.classes) | list %}
{%- if internal %}
   .. rubric:: {{ _('Classes') }}

   .. autosummary::
   {% for item in internal %}
      {{ item }}
   {%- endfor %}
   {% endif %}
{%- else %}
{{ super() }}
{%- endif %}
{%- endblock %}

{%- block modules %}
{%- if public %}
.. rubric:: Import from ``zea.beamform``

.. currentmodule:: zea.beamform

.. autosummary::
{% for item in public.classes + public.functions %}
   {{ item }}
{%- endfor %}
{% for item in public.classes %}
.. autoclass:: {{ item }}
{% endfor %}
{%- for item in public.functions %}
.. autofunction:: {{ item }}
{% endfor %}
{%- endif %}
{{ super() }}
{%- endblock %}
